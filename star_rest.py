import json
import networkx as nx
import numpy as np
from typing import Dict, Any, List, Tuple, Optional
import re
import json
from torch_geometric.data import Data
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool, BatchNorm
import torch.optim as optim
import random
from collections import deque
import time
import matplotlib.pyplot as plt
import requests
import sys
import yaml
import copy
import os
from sklearn.metrics.pairwise import cosine_similarity
from gensim.scripts.glove2word2vec import glove2word2vec
from gensim.models import KeyedVectors
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.tensorboard import SummaryWriter
import logging
from datetime import datetime
import math
from urllib.parse import urlparse
import concurrent.futures
import threading
import asyncio
import hashlib
from intensification_fuzzer import fuzz_http_request_async
from corrected_async_fuzzer import c_fuzz_http_request_async
import argparse
import traceback
from param_config import PARAM_CONFIG


HTTP_METHODS = ['get', 'post', 'put', 'delete', 'patch', 'options']
MAIN_URL = ''
EPISODE_LENGTH_MULTIPLIER = 20
PPO_MINIBATCH = 64
NONE_TOKEN = "<NONE>"  # 字符串参数显式"不带该参数"哨兵；空串 '' 表示"带参数但值为空"

# ---------------- Web 系统集成：结构化进度 / bug 输出 ----------------
# 容器内 WORKDIR=/data，以下默认值即落在任务目录；也可用环境变量覆盖
PROGRESS_FILE = os.environ.get('PROGRESS_FILE', './progress.json')
COVERAGE_FILE = os.environ.get('COVERAGE_FILE', './coverage.json')
BUGS_FILE = os.environ.get('BUGS_FILE', './bugs.jsonl')            # 主 RL 进程写（单线程，无需锁）
FUZZER_BUGS_FILE = os.environ.get('FUZZER_BUGS_FILE', './bugs_fuzzer.jsonl')  # fuzzer 线程写（独立文件，零锁）

_progress_last_ts = [0.0]
_coverage_last_ts = [0.0]


def _append_jsonl(file_path, obj):
    try:
        with open(file_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(obj, ensure_ascii=False) + '\n')
    except Exception as e:
        LOGGER.info('[-] _append_jsonl except: {}'.format(e))


def record_fuzzer_bug(source, item):
    """fuzzer 线程回传触发 5xx 的变异请求。item 为原始请求字符串，
    或 fuzzer 新版返回的 {'raw':..., 'status':..., 'response_body':...} 字典（含响应便于复现验证）。"""
    try:
        rec = {
            'source': source,
            'md5': None,
            'status_code': None,
            'raw_request': None,
            'response_headers': {},
            'response_body': '',
        }
        if isinstance(item, dict):
            rec['md5'] = str_to_md5(item.get('raw', ''))
            rec['status_code'] = item.get('status')
            rec['raw_request'] = item.get('raw', '')
            rec['response_body'] = (item.get('response_body') or '')[:4096]
        else:
            rec['md5'] = str_to_md5(item)
            rec['raw_request'] = item
        _append_jsonl(FUZZER_BUGS_FILE, rec)
    except Exception as e:
        LOGGER.info('[-] record_fuzzer_bug except: {}'.format(e))


def write_progress(start_time, max_time, attempted, agent, current=None, phase='eval',
                   extra=None, cover_info=None, cover_error=None, cover_4xx=None):
    """周期性把结构化进度写入 PROGRESS_FILE（Web 系统轮询读取），≥2s 节流，原子写；
    同时 ≥10s 写一次操作覆盖快照 COVERAGE_FILE。
    训练模式下 cover_info/cover_error 每 episode 会被 env_step 清零，因此训练循环维护
    跨 episode 的累计计数并通过 cover_info/cover_error 参数传入（eval 模式不传，用 agent 自身）。"""
    now = time.time()
    if now - _progress_last_ts[0] < 2.0:
        return
    _progress_last_ts[0] = now
    ci = cover_info if cover_info is not None else agent.cover_info
    ce = cover_error if cover_error is not None else agent.cover_error
    # Q3：4xx 计数（error_count = 4xx + 5xx，对齐基线口径；bug_count_5xx 口径不变）
    c4 = cover_4xx if cover_4xx is not None else getattr(agent, 'cover_4xx', [0] * len(ci))
    data = {
        'phase': phase,
        'elapsed': round(now - start_time, 1),
        'max_time': max_time,
        'attempted': attempted,
        'total_operations': len(agent.h_nodes),
        'covered_operations': sum(1 for c in ci if c > 0),
        'success_count_2xx': sum(ci),
        'bug_count_5xx': sum(ce),
        'current_request': current or {},
        'updated_at': datetime.utcnow().isoformat() + 'Z',
    }
    if extra:
        data.update(extra)
    try:
        tmp_path = PROGRESS_FILE + '.tmp'
        with open(tmp_path, 'w', encoding='utf-8') as f:
            json.dump(data, f)
        os.replace(tmp_path, PROGRESS_FILE)
    except Exception as e:
        LOGGER.info('[-] write_progress except: {}'.format(e))

    if now - _coverage_last_ts[0] >= 10.0:
        _coverage_last_ts[0] = now
        try:
            rows = []
            for op_id, api_info in agent.id_obj_map.items():
                rows.append({
                    'op_id': op_id,
                    'method': api_info.get('method'),
                    'path': api_info.get('path'),
                    'success_count': ci[op_id] if op_id < len(ci) else 0,
                    'error_count': (ce[op_id] if op_id < len(ce) else 0)
                                   + (c4[op_id] if op_id < len(c4) else 0),
                })
            tmp_path = COVERAGE_FILE + '.tmp'
            with open(tmp_path, 'w', encoding='utf-8') as f:
                json.dump(rows, f)
            os.replace(tmp_path, COVERAGE_FILE)
        except Exception as e:
            LOGGER.info('[-] write_coverage except: {}'.format(e))


def run_fuzzer_in_thread(example_raw):
    """线程池任务：在线程内执行异步 fuzz"""
    # 注意：fuzz_http_request_async 签名没有 output_dir 参数，5xx 结果在返回值 result["5xx"] 中
    result = asyncio.run(fuzz_http_request_async(example_raw, concurrency=20))
    for raw in result.get('5xx', []):
        record_fuzzer_bug('fuzzer_a', raw)
    return result

def run_c_fuzzer_in_thread(example_raw):
    """线程池任务：在线程内执行异步 fuzz"""
    result = asyncio.run(c_fuzz_http_request_async(example_raw, output_dir='./tmp', concurrency=20))
    for raw in result.get('5xx', []):
        record_fuzzer_bug('fuzzer_b', raw)
    return result

# ------------------------------------------------------------------------------------------------------------------------------


class RealTimeLogger:
    """实时日志工具类"""
    
    @staticmethod
    def get_logger(name='SAPPO', log_file=None, level=logging.INFO):
        """获取配置好的logger实例"""
        
        logger = logging.getLogger(name)
        
        # 如果logger已经配置过，直接返回
        if logger.handlers:
            return logger
        
        logger.setLevel(level)
        
        # 清除默认handler
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
        
        # 创建formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%H:%M:%S'  # 只显示时间，更简洁
        )
        
        # 控制台handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        console_handler.setLevel(level)
        logger.addHandler(console_handler)
        
        # 文件handler（如果指定了日志文件）
        if log_file:
            # 确保日志目录存在
            log_dir = os.path.dirname(log_file)
            if log_dir:
                os.makedirs(log_dir, exist_ok=True)
            
            file_handler = logging.FileHandler(log_file, mode='w', encoding='utf-8')
            file_handler.setFormatter(formatter)
            file_handler.setLevel(level)
            logger.addHandler(file_handler)
        
        # 防止传递给root logger
        logger.propagate = False

        # ========== 关键：注册全局异常钩子，捕获未捕获的异常 ==========
        def handle_uncaught_exception(exc_type, exc_value, exc_traceback):
            # 忽略 KeyboardInterrupt（Ctrl+C 退出），不记录为崩溃日志
            if issubclass(exc_type, KeyboardInterrupt):
                sys.__excepthook__(exc_type, exc_value, exc_traceback)
                return
            
            # 将异常信息（含堆栈）写入日志（级别设为CRITICAL，突出显示）
            logger.critical(
                "Critical error: ",
                exc_info=(exc_type, exc_value, exc_traceback)  # 自动包含堆栈跟踪
            )

        # 替换默认的异常处理函数
        sys.excepthook = handle_uncaught_exception
        
        return logger


LOGGER = RealTimeLogger.get_logger(
    name='STAR_LOG',
    log_file='star-rest.log'
)




# 构建api端点初始信息
def build_api_obj_from_oas(path, method, oas_doc):
    """
    兼容 OpenAPI 3.0 和 Swagger 2.0
    """
    method = method.lower()
    op = oas_doc.get("paths", {}).get(path, {}).get(method, {})
    is_oas3 = "openapi" in oas_doc and oas_doc["openapi"].startswith("3")

    if is_oas3:
        request_body = op.get("requestBody", {})
    else:
        # Swagger 2.0 把请求体放在 parameters 中
        body_params = [p for p in op.get("parameters", []) if p.get("in") == "body"]
        request_body = {}
        if body_params:
            request_body = {
                "content": {
                    "application/json": {
                        "schema": body_params[0].get("schema", {})
                    }
                }
            }

    return {
        "path": path,
        "method": method,
        "parameters": op.get("parameters", []),
        "requestBody": request_body,
        "responses": op.get("responses", {})
    }


# ---------- 嵌套参数（body 递归展开与组装，v3 设计 2026-12） ----------
# 设计决策：拍平到叶子（dotted 名）+ 组装时还原嵌套结构；array[object] 固定单元素；
# 深度上限防爆炸，$ref visited 防循环引用；urlencoded body 保持第一层拍平（无法表达嵌套）。
MAX_NESTED_DEPTH = 4    # body 内嵌套层数上限（body 根为第 0 层，超出拍平为 string）
ARRAY_SEG = '[]'        # dotted 名中以 [] 结尾的段表示"定长单元素数组"
ROOT_ARRAY_PREFIX = 'bodyarray[]'   # 整个 body 是根级数组时的叶子名前缀


def _resolve_schema(schema, components, visited=None):
    """解析 $ref / allOf / anyOf / oneOf，返回等效 schema dict；解析失败返回 {}。
    visited 防 components 循环引用；allOf 合并 properties+required；
    anyOf/oneOf 取第一个 object 分支（保守策略）。"""
    if not isinstance(schema, dict):
        return {}
    if visited is None:
        visited = set()
    if '$ref' in schema:
        ref_name = schema['$ref'].split('/')[-1]
        if ref_name in visited or ref_name not in components:
            return {}
        return _resolve_schema(components[ref_name], components, visited | {ref_name})
    if 'allOf' in schema:
        merged = {'properties': {}, 'required': []}
        for sub in schema['allOf']:
            sub = _resolve_schema(sub, components, visited)
            merged['properties'].update(sub.get('properties', {}))
            merged['required'].extend(r for r in sub.get('required', []) if r not in merged['required'])
        for k in ('type', 'description', 'default'):
            if k in schema:
                merged[k] = schema[k]
            elif any(k in _resolve_schema(s, components, visited) for s in schema['allOf']):
                merged.setdefault(k, schema.get(k))
        if not merged['required']:
            merged.pop('required')
        if not merged['properties']:
            merged.pop('properties')
        return merged
    for comb in ('anyOf', 'oneOf'):
        if comb in schema and isinstance(schema[comb], list) and schema[comb]:
            for sub in schema[comb]:
                sub = _resolve_schema(sub, components, visited)
                if sub.get('type') == 'object' or 'properties' in sub:
                    return sub
            return _resolve_schema(schema[comb][0], components, visited)
    return schema


def _scalar_leaf_info(schema, components, visited=None):
    """从叶子 schema 提取 (p_type, enum_list, array_type, default)。
    非 scalar 类型（object/无类型）一律拍平为 string（与旧约定一致）。"""
    schema = _resolve_schema(schema, components, visited)
    if not schema:
        return 'string', [], 'string', ''
    if 'enum' in schema:
        return 'enum', list(schema['enum']), 'string', schema.get('default', '')
    p_type = schema.get('type') or 'string'
    if p_type == 'array':
        items = _resolve_schema(schema.get('items', {}), components, visited)
        a_type = items.get('type', 'string')
        if a_type not in ('string', 'integer', 'number', 'boolean'):
            a_type = 'string'
        return 'array', [], a_type, items.get('default', '')
    if p_type not in ('string', 'integer', 'number', 'boolean'):
        p_type = 'string'
    return p_type, [], 'string', schema.get('default', '')


def _register_leaf(out, name, p_type, enum_list, array_type, default, description, required=False, extra=None):
    """登记一个叶子参数，字段与旧 request_params 条目完全一致（+required、可选 extra）。"""
    # 整数启发式沿用旧逻辑：末段名以 id/Id/ID 结尾且无明确类型时视为 integer
    if name.split('.')[-1].endswith(('id', 'Id', 'ID')):
        if not p_type or p_type == 'string':
            p_type = 'integer'
    entry = {
        'type': p_type or 'string',
        'in': 'body',
        'enum_list': enum_list,
        'array_type': array_type,
        'default': default,
        'description': description,
        'required': bool(required),
    }
    if extra:
        entry.update(extra)
    out[name] = entry


def _expand_body_leaves(schema, components, out, prefix='', depth=0, visited=None,
                        required=False, skip_top_level=None):
    """把 body schema 递归展开到叶子，dotted 名登记进 out（value 与旧条目同构）。
    - object：逐 property 递归（depth+1）
    - array[object]：元素 object 进入 [] 段（定长单元素约定）；根级数组用 ROOT_ARRAY_PREFIX
    - array[scalar]：登记为 type=array 的叶子（value 是 list，组装时原样写入）
    - 超过 MAX_NESTED_DEPTH 或循环引用：拍平为 string（旧约定）
    - skip_top_level：顶层与这些名字相同的字段整体跳过（path 参数优先，沿用旧规则）"""
    if visited is None:
        visited = set()
    schema = _resolve_schema(schema, components, visited)
    if not schema:
        return
    p_type = schema.get('type', '')

    if 'properties' in schema or p_type == 'object':
        if not schema.get('properties'):
            # 无 properties 的 object（schema 未给出字段结构）：拍平为 string 叶子，
            # 与旧约定一致——绝不能静默丢字段（gitlab commits 的 actions 即此形态）
            if prefix:
                _register_leaf(out, prefix, 'string', [], 'string', '', schema.get('description', ''), required)
            return
        if depth >= MAX_NESTED_DEPTH:
            # 深度超限：整个子对象拍平为 string 叶子（值=JSON 串），与旧约定一致
            if prefix:
                _register_leaf(out, prefix, 'string', [], 'string', '', schema.get('description', ''), required)
            return
        req_set = set(schema.get('required', []))
        for k, v in schema.get('properties', {}).items():
            child_prefix = f"{prefix}.{k}" if prefix else k
            if prefix == '' and skip_top_level and k in skip_top_level:
                continue  # 顶层与 path 参数同名的字段：path 优先
            _expand_body_leaves(v, components, out, child_prefix, depth + 1, visited,
                                k in req_set, skip_top_level)
        return

    if p_type == 'array':
        items = _resolve_schema(schema.get('items', {}), components, visited)
        if 'properties' in items:
            # 有字段结构的对象数组：进入 [] 段递归（定长单元素）
            if depth >= MAX_NESTED_DEPTH:
                if prefix:
                    _register_leaf(out, prefix, 'string', [], 'string', '', schema.get('description', ''), required)
                return
            if prefix == '':
                arr_prefix = ROOT_ARRAY_PREFIX      # 整个 body 是对象数组
                extra = {'body_array_root': True}
            else:
                arr_prefix = prefix + ARRAY_SEG     # 嵌套级对象数组
                extra = None
            req_set = set(items.get('required', []))
            for k, v in items.get('properties', {}).items():
                if k in (skip_top_level or ()) and prefix == '':
                    continue
                _expand_body_leaves(v, components, out, f"{arr_prefix}.{k}", depth + 1, visited,
                                    k in req_set, skip_top_level)
            # extra 标记需要写到该组叶子：改写刚登记的条目
            if extra:
                for nm, e in out.items():
                    if nm.startswith(arr_prefix + '.') or nm == arr_prefix:
                        e.update(extra)
            return
        # 标量数组或无字段结构的对象数组（如 gitlab actions）：登记为标量数组叶子。
        # 注意名字不带 [] 后缀——value 本身就是 list，组装时整体写入该键；
        # [] 后缀保留给"需要下降进元素"的对象数组段，两种语义不冲突
        a_type = items.get('type', 'string')
        if a_type not in ('string', 'integer', 'number', 'boolean'):
            a_type = 'string'
        if prefix == '':
            return  # 根级标量/无结构数组：由 get_op_params 的 bodyarray 分支按旧约定登记
        _register_leaf(out, prefix, 'array', [], a_type,
                       items.get('default', ''), schema.get('description', ''), required)
        return

    # 标量叶子
    p_type2, enum2, arr2, def2 = _scalar_leaf_info(schema, components, visited)
    if prefix == '':
        return  # body 根不是 object/array（少见），无叶子可登记
    _register_leaf(out, prefix, p_type2, enum2, arr2, def2,
                   schema.get('description', ''), required)


def _dotted_set(root, segs, value):
    """按 dotted 段写入嵌套 dict/list；以 [] 结尾的段表示定长单元素数组（不存在则建 [{}]）。"""
    cur = root
    for i, seg in enumerate(segs):
        last = (i == len(segs) - 1)
        if seg.endswith(ARRAY_SEG):
            key = seg[:-len(ARRAY_SEG)]
            lst = cur.get(key)
            if not isinstance(lst, list) or not lst:
                lst = [{}]
                cur[key] = lst
            if not isinstance(lst[0], dict):
                lst[0] = {}
            cur = lst[0]
        else:
            if last:
                cur[seg] = value
            else:
                nxt = cur.get(seg)
                if not isinstance(nxt, dict):
                    nxt = {}
                    cur[seg] = nxt
                cur = nxt


def _prune_empty(obj):
    """递归删掉空的 dict/list 子节点（子对象叶子全 <NONE> 时整体省略，避免发出 {}）。"""
    if isinstance(obj, dict):
        cleaned = {}
        for k, v in obj.items():
            v2 = _prune_empty(v)
            if isinstance(v2, (dict, list)) and not v2:
                continue
            cleaned[k] = v2
        return cleaned
    if isinstance(obj, list):
        cleaned = [_prune_empty(v) for v in obj]
        return [v for v in cleaned if not (isinstance(v, (dict, list)) and not v)]
    return obj


def _assemble_body_param(entries):
    """把 [(dotted 名, value)] 组装回嵌套 body dict。
    <NONE>/[<NONE>]/0/[0] 的叶子省略；子对象叶子全空则整个子对象省略。"""
    root = {}
    for name, value in entries:
        if value in (NONE_TOKEN, [NONE_TOKEN], 0, [0]):
            continue
        _dotted_set(root, name.split('.'), value)
    return _prune_empty(root) or {}


def _assemble_root_array_body(entries):
    """根级对象数组的 body（bodyarray[].field...）：固定单元素，组装成 [ { ... } ]。"""
    elem = {}
    plen = len(ROOT_ARRAY_PREFIX) + 1  # 'bodyarray[].'
    for name, value in entries:
        if value in (NONE_TOKEN, [NONE_TOKEN], 0, [0]):
            continue
        rest = name[plen:] if name.startswith(ROOT_ARRAY_PREFIX + '.') else name
        _dotted_set(elem, rest.split('.'), value)
    pruned = _prune_empty(elem)
    return [pruned] if pruned else []


def _response_schema_keys(schema, components, out, prefix='', depth=0, visited=None):
    """递归收集响应 schema 字段名进 out：完整 dotted 路径 + 每级叶子名。
    （建 producer-consumer 边用：嵌套字段既能按全路径匹配，也保留旧的末段匹配。）"""
    if visited is None:
        visited = set()
    schema = _resolve_schema(schema, components, visited)
    if not schema or depth > MAX_NESTED_DEPTH:
        return
    p_type = schema.get('type', '')
    if 'properties' in schema or p_type == 'object':
        for k, v in schema.get('properties', {}).items():
            full = f"{prefix}.{k}" if prefix else k
            out.add(k)
            out.add(full)
            _response_schema_keys(v, components, out, full, depth + 1, visited)
        return
    if p_type == 'array':
        _response_schema_keys(schema.get('items', {}), components, out, prefix, depth + 1, visited)
    elif '$ref' in schema:
        ref = schema['$ref'].split('/')[-1]
        if ref in components and ref not in visited:
            _response_schema_keys(components[ref], components, out, prefix, depth, visited | {ref})


# 输入：api_obj，components
# 输出：(request_params, request_param_set, response_param_set)
def get_op_params(api_obj, components):
    path = api_obj.get('path')
    method = api_obj.get('method')

    request_params = {}

    request_param_set = set()
    response_param_set = set()

    # request
    for p in api_obj.get('parameters', []):
        p_name = p.get('name', '')
        p_in = p.get('in', 'query')
        # 同名参数冲突时 path 优先：若已记录该名字的 path 版本，则跳过后续同名的 query/body/header
        # （否则 dict 按名覆盖会把 path 版本冲掉，导致 URL 占位符 {id} 无法替换 → 401）
        if p_name in request_params and request_params[p_name].get('in') == 'path' and p_in != 'path':
            continue
        p_schema = p.get('schema', {})
        p_default = ''
        p_description = p.get('description', '')
        if not p_description:
            p.get('schema', {}).get('description', '')
        try:
            enum_list = []
            if 'enum' in p.get('schema'):
                p_type = 'enum'
                enum_list = p.get('schema').get('enum')
            else:
                p_type = p.get('schema').get('type')
                p_default = p.get('schema').get('default', '')
        except:
            p_type = 'string'

        array_type = 'string'
        try:
            if p_type == 'array':
                array_type = p.get('schema').get("items").get('type', 'string')
                p_default = p.get('schema').get("items").get('default', '')
        except:
            array_type = 'string'
        if array_type == 'object':
            array_type = 'string'

        if p_name.endswith('id') or p_name.endswith('Id') or p_name.endswith('ID'):
            if not p_type or p_type == 'string':
                p_type = 'integer'

        request_params[p_name] = {
            'type': p_type or 'string',
            'in': p_in,
            'enum_list': enum_list,
            'array_type': array_type,
            'default': p_default,
            'description': p_description
        }
        request_param_set.add(p_name)


    body_content = api_obj.get('requestBody', {}).get('content', {})
    body_param_schema = {}
    request_body_type = ''
    if 'application/x-www-form-urlencoded' in body_content:
        body_param_schema = body_content.get('application/x-www-form-urlencoded', {}).get('schema', {})
        request_body_type = 'urlencoded'
    elif 'application/json' in body_content:
        body_param_schema = body_content.get('application/json', {}).get('schema', {})
        body_p_name = 'json'
        request_body_type = 'json'

    if body_param_schema:
        p_body_type = body_param_schema.get('type', '')
        # path 参数名集合：body 顶层与 path 同名的字段让位（沿用旧 path-priority 规则）
        path_names = {n for n, e in request_params.items() if e.get('in') == 'path'}
        # 展开前的键集合：展开后新增的键加入 request_param_set
        pre_keys = set(request_params.keys())

        if request_body_type == 'urlencoded':
            # urlencoded 无法表达嵌套：保持旧的"第一层拍平"逻辑（逐字段登记，object 拍平 string）
            if p_body_type == 'object':
                for k, v in body_param_schema.get('properties', {}).items():
                    p_name = k
                    if p_name in path_names:
                        continue
                    p_type2, enum2, arr2, def2 = _scalar_leaf_info(v, components)
                    if p_type2 == 'object':
                        p_type2 = 'string'
                    _register_leaf(request_params, p_name, p_type2, enum2, arr2, def2,
                                   v.get('description', ''))
            elif p_body_type == 'array':
                p_name = path.replace('/', '.') + '.' + method + '.' + 'bodyarray|' + body_p_name
                _, _, arr2, def2 = _scalar_leaf_info(body_param_schema, components)
                request_params[p_name] = {
                    'type': 'array', 'in': 'body', 'enum_list': [], 'array_type': arr2,
                    'default': def2,
                    'description': api_obj.get('requestBody', {}).get('description', ''),
                }
            elif '$ref' in body_param_schema:
                ref_schema = _resolve_schema(body_param_schema, components)
                if ref_schema.get('type') == 'object':
                    for k, v in ref_schema.get('properties', {}).items():
                        if k in path_names:
                            continue
                        p_type2, enum2, arr2, def2 = _scalar_leaf_info(v, components)
                        if p_type2 == 'object':
                            p_type2 = 'string'
                        _register_leaf(request_params, k, p_type2, enum2, arr2, def2,
                                       v.get('description', ''))
        else:
            # json body：递归展开到叶子（嵌套参数支持的核心路径）
            if p_body_type == 'array':
                items = _resolve_schema(body_param_schema.get('items', {}), components)
                if 'properties' in items:
                    # 根级对象数组（有字段结构）：叶子登记为 bodyarray[].field（固定单元素）
                    _expand_body_leaves(body_param_schema, components, request_params, depth=0)
                else:
                    # 根级标量数组 / 无字段结构对象数组：沿用旧 bodyarray 命名（env_step 有专门分支）
                    p_name = path.replace('/', '.') + '.' + method + '.' + 'bodyarray|' + body_p_name
                    _, _, arr2, def2 = _scalar_leaf_info(body_param_schema, components)
                    request_params[p_name] = {
                        'type': 'array', 'in': 'body', 'enum_list': [], 'array_type': arr2,
                        'default': def2,
                        'description': api_obj.get('requestBody', {}).get('description', ''),
                    }
            elif p_body_type == 'object':
                _expand_body_leaves(body_param_schema, components, request_params,
                                    skip_top_level=path_names)
            elif '$ref' in body_param_schema:
                _expand_body_leaves(body_param_schema, components, request_params,
                                    skip_top_level=path_names)

        request_param_set.update(set(request_params.keys()) - pre_keys)
    # response：递归收集字段名（完整 dotted 路径 + 每级叶子名），嵌套结构建更准的依赖边
    success_res = api_obj.get('responses', {}).get('200', {})
    res_content = success_res.get('content', {})
    if res_content:
        res_schema = res_content.get('application/json', {}).get('schema')
        if not res_schema:
            res_schema = res_content.get('*/*', {}).get('schema')
        if res_schema:
            _response_schema_keys(res_schema, components, response_param_set)

    return request_params, request_param_set, response_param_set, request_body_type


# 文本嵌入
def encode_text_tokens(tokens, embedding_model, max_len, dim, fallback_std=0.01):
    embeddings = []
    for t in tokens[:max_len]:
        t = t.lower()
        if t in embedding_model:
            vec = embedding_model[t]
            # 调整维度
            if vec.shape[0] != dim:
                if vec.shape[0] > dim:
                    vec = vec[:dim]
                else:
                    vec = np.pad(vec, (0, dim - vec.shape[0]))
        else:
            vec = np.zeros(dim, dtype=np.float32)
        embeddings.append(vec)

    # padding
    while len(embeddings) < max_len:
        embeddings.append(np.zeros(dim, dtype=np.float32))

    # 转为矩阵
    emb_stack = np.stack(embeddings)

    # 检查是否全为 0
    if np.all(emb_stack == 0):
        # 全 OOV/空输入：返回固定常向量（避免全 0 且确定——rollout 与 PPO 重算的
        # param_embedding 必须逐位一致，随机回退会破坏 log_prob 复算）
        return np.full(dim, 0.01, dtype=np.float32)
    
    # 否则返回平均
    return np.mean(emb_stack, axis=0).astype(np.float32)


def api_encoder_fn(method, path, param_names, response_tokens,
                   embedding_model,
                   embedding_dim=50,
                   max_uri_tokens=50,
                   max_param_tokens=50,
                   max_resp_tokens=50):
    """
    输入：OpenAPI operation 的完整信息（含 path, method, parameters, requestBody, responses 等）
    输出：torch.Tensor，维度 = 6 + 3 × embedding_dim（方法 + URI + 请求参数 + 响应字段）
    """

    # 1. HTTP 方法 one-hot
    method_one_hot = np.zeros(len(HTTP_METHODS), dtype=np.float32)
    if method in HTTP_METHODS:
        method_idx = HTTP_METHODS.index(method)
        method_one_hot[method_idx] = 1.0

    # 2. URI 结构嵌入
    uri_tokens = re.split(r"[\/{}\-_:]", path)
    uri_tokens = [t for t in uri_tokens if t]
    uri_embedding = encode_text_tokens(uri_tokens, embedding_model, max_uri_tokens, embedding_dim)



    # 3. 请求参数名嵌入（parameters + requestBody）
    param_names = list(param_names)
    param_embedding = encode_text_tokens(param_names, embedding_model, max_param_tokens, embedding_dim)

    # 4. 响应字段名嵌入（静态 schema）
    response_tokens = list(response_tokens)
    response_embedding = encode_text_tokens(response_tokens, embedding_model, max_resp_tokens, embedding_dim)

    # 5. 拼接所有嵌入
    vec = np.concatenate([
        method_one_hot,     # 6
        uri_embedding,      # embedding_dim
        param_embedding,    # embedding_dim
        response_embedding  # embedding_dim
    ])  # → shape: 6 + 3 × embedding_dim

    result = torch.tensor(vec, dtype=torch.float32)

    # sfish debug
    if torch.isnan(result).any() or torch.isinf(result).any():
        LOGGER.info(f"[--] NaN/Inf in API embedding")

    return result


# 构建数据依赖图
def build_operation_dependency_graph(oas_doc, embedding_model,
                                     embedding_dim=50, max_uri_tokens=20,
                                     max_param_tokens=100, max_resp_tokens=100):
    """
    基于 OpenAPI 文档构建 API 操作依赖图，使用统一的 api_encoder_fn 编码节点嵌入。
    """
    global MAIN_URL
    MAIN_URL = oas_doc.get("servers", {})[0].get("url")


    G = nx.DiGraph()
    paths = oas_doc.get("paths", {})
    components = oas_doc.get("components", {}).get("schemas", {}) or oas_doc.get("definitions", {})

    operation_outputs = {}
    operation_inputs = {}

    string_set = set()

    op_id_counter = 0
    id_obj_map = {}  # op_id -> api_obj

    param_dict = {}  # param_name -> id
    param_num = 0

    request_params_dict = {}  # ip_id -> request_params_name_list

    request_body_type_dict = {}  # ip_id -> request_body_type

    for path, ops in paths.items():
        for method in ops:
            if method.lower() not in HTTP_METHODS:
                continue

            op_id = op_id_counter
            op_id_counter += 1
            api_obj = build_api_obj_from_oas(path, method.lower(), oas_doc)
            id_obj_map[op_id] = api_obj

            request_params, request_param_set, response_param_set, request_body_type = get_op_params(api_obj, components)
            request_params_dict[op_id] = copy.deepcopy(request_params)
            request_body_type_dict[op_id] = request_body_type

            string_set = string_set.union(request_param_set)
            string_set = string_set.union(response_param_set)

            static_feature = api_encoder_fn(method, path, request_param_set, response_param_set, embedding_model, 
                                            embedding_dim, max_uri_tokens, max_param_tokens, max_resp_tokens)

            feature_vector = static_feature.numpy()
            G.add_node(op_id, feature_vector=feature_vector)

            operation_inputs[op_id] = list(request_param_set)
            operation_outputs[op_id] = list(response_param_set)

            for p in list(request_param_set):
                if p not in param_dict:
                    param_dict[p] = {}  # request_params[p] 
                    # here
                    param_dict[p]['param_id'] = param_num
                    param_dict[p]['type'] = request_params[p]['type']
                    param_dict[p]['enum_list'] = request_params[p]['enum_list']
                    param_dict[p]['array_type'] = request_params[p]['array_type']

                    default_value = request_params[p].get('default', '')
                    p_description = request_params[p].get('description', '')
                    p_value = [one for one in re.split(r'[ ,.;:\'"\{\}\[\]\(\)\n]', p_description) if one]

                    if default_value:
                        string_set.add(default_value)
                        p_value.append(default_value)
                    p_value.append('')

                    param_dict[p]['param_id'] = param_num
                    param_dict[p]['param_values'] = list(set(p_value))
                    param_num += 1
                else:
                    default_value = request_params[p].get('default', '')
                    p_description = request_params[p].get('description', '')
                    p_enum_list = request_params[p].get('enum_list', [])
                    p_value = [one for one in re.split(r'[ ,.;:\'"\{\}\[\]\(\)\n]', p_description) if one]
                    if default_value:
                        string_set.add(default_value)
                        p_value.append(default_value)

                    param_values = param_dict[p]['param_values']
                    param_values.extend(p_value)
                    param_dict[p]['param_values'] = list(set(param_values))

                    param_enum_list = param_dict[p]['enum_list']
                    param_enum_list.extend(p_enum_list)
                    param_dict[p]['enum_list'] = list(set(param_enum_list))



    for target_op, target_inputs in operation_inputs.items():
        target_input_names = set(p.lower() for p in target_inputs)
        for source_op, source_outputs in operation_outputs.items():
            if source_op == target_op:
                continue
            source_output_names = set(p.lower() for p in source_outputs)
            if source_output_names & target_input_names:
                G.add_edge(target_op, source_op)

    string_set.add('http://www.test.com')
    string_set.add('abc@test.com')
    string_set.add('')

    return G, id_obj_map, request_params_dict, param_dict, list(string_set), request_body_type_dict


# 查看所有节点及其属性
def view_graph(G):
    LOGGER.info('G.nodes: {}'.format(len(G.nodes)))
    LOGGER.info('G.edges: {}'.format(len(G.edges)))

def flatten_json_keys(json_obj, prefix=''):
    """
    将 JSON 对象展开成键名列表（支持嵌套结构）
    例如：{"data": {"user": {"id": 1}}} → ["data", "data.user", "data.user.id"]
    """
    keys = []
    if isinstance(json_obj, dict):
        for k, v in json_obj.items():
            full_key = f"{prefix}.{k}" if prefix else k
            keys.append(full_key)
            keys.extend(flatten_json_keys(v, full_key))
    elif isinstance(json_obj, list):
        for i, item in enumerate(json_obj):
            keys.extend(flatten_json_keys(item, prefix))
    return keys


def flatten_json_key_value(resp_json, parent_key=""):
    flat_keys = []
    try:
        if isinstance(resp_json, dict):
            for key, value in resp_json.items():
                current_key = f"{parent_key}.{key}" if parent_key else key
                flat_keys.extend(flatten_json_key_value(value, current_key))
        elif isinstance(resp_json, list):
            for idx, item in enumerate(resp_json):
                current_key = f"{parent_key}[{idx}]" if parent_key else f"[{idx}]"
                flat_keys.extend(flatten_json_key_value(item, current_key))
        elif isinstance(resp_json, (str, int, float, bool)):
            if parent_key:
                value_str = str(resp_json).lower() if isinstance(resp_json, bool) else str(resp_json)
                flat_keys.append(f"{parent_key}={value_str}")
        else:
            pass
    except:
        pass
    return flat_keys


def get_value_from_response(resp_json, result):
    keys = flatten_json_key_value(resp_json)
    for key in keys:
        if '=' not in key:
            continue
        key_name, value = key.split('=', 1)  # split 限一次：值本身可能含 '='
        # 全路径存储（数组索引 [n] 归一化为 []，与 dotted 参数名约定对齐，
        # 嵌套叶子如 address.city / items[].sku 可按全路径复用响应值）
        full_key = re.sub(r'\[\d+\]', '[]', key_name)
        if full_key not in result:
            result[full_key] = set()
        result[full_key].add(value)
        # 末段名存储（保持旧的裸名复用行为）
        name = key_name.split('.')[-1]
        if name not in result:
            result[name] = set()
        result[name].add(value)
    if keys:
        serializable_result = {}
        for k, v in result.items():
            serializable_result[k] = list(v)  # set -> list
        with open("./resp_kv.json", "w") as f:
            json.dump(serializable_result, f, ensure_ascii=False, indent=4)
    return



def build_vocab_and_embedding(embedding_model, embedding_dim=50):
    """
    将 gensim 的 KeyedVectors 转换成 torch.nn.Embedding
    Args:
        embedding_model: gensim KeyedVectors
        embedding_dim: 词向量维度
    Returns:
        vocab: dict, {word: idx}
        embedding_layer: torch.nn.Embedding
    """
    vocab = {word: i+1 for i, word in enumerate(embedding_model.index_to_key)}  # id从1开始，0留给PAD
    embedding_matrix = np.zeros((len(vocab)+1, embedding_dim), dtype=np.float32)

    for word, idx in vocab.items():
        vec = embedding_model[word]
        if vec.shape[0] > embedding_dim:
            vec = vec[:embedding_dim]
        elif vec.shape[0] < embedding_dim:
            vec = np.pad(vec, (0, embedding_dim - vec.shape[0]))
        embedding_matrix[idx] = vec

    embedding_layer = nn.Embedding.from_pretrained(torch.tensor(embedding_matrix), freeze=True, padding_idx=0)
    return vocab, embedding_layer

def text_to_ids(tokens, vocab, max_tokens=10000):
    """
    将 tokens 映射为 id 序列
    """
    ids = [vocab.get(t, 0) for t in tokens[:max_tokens]]  # OOV → 0
    return ids


def get_json_embeddings(jsons, vocab, embedding_model, max_tokens=10000, embedding_dim=50):
    """
    批量计算多个 JSON 的 embedding
    Args:
        response_jsons: list of JSON
        vocab: {token: idx}
        embedding_model: torch.nn.Embedding
        max_tokens: 最大 token 数
        embedding_dim: 输出维度
    Returns:
        torch.Tensor, shape [B, embedding_dim]
    """
    # === 提取 token 序列 ===
    all_token_lists = []
    for resp_json in jsons:
        tokens = flatten_json_keys(resp_json)
        # dotted 名（address.city / items[].sku）拆成子词，让 GloVe 能命中各段
        subtokens = []
        for t in tokens:
            if isinstance(t, str):
                subtokens.extend(seg for seg in t.lower().split('.') if seg)
        all_token_lists.append(subtokens)

    # === 转换成索引序列 ===
    token_ids_batch = [text_to_ids(tokens, vocab, max_tokens) for tokens in all_token_lists]
    max_len = max(len(seq) for seq in token_ids_batch) if token_ids_batch else 1
    max_len = min(max_len, max_tokens)

    # padding
    padded = [seq[:max_len] + [0] * (max_len - len(seq)) for seq in token_ids_batch]
    token_ids = torch.tensor(padded, dtype=torch.long, device=embedding_model.weight.device)  # [B, L]

    # === embedding lookup ===
    embedded = embedding_model(token_ids)  # [B, L, D]

    # === mask 计算真实 token 数 ===
    mask = (token_ids != 0).unsqueeze(-1).float()   # [B, L, 1]

    # === masked mean pooling (只对真实 token 求平均) ===
    sum_emb = (embedded * mask).sum(dim=1)          # [B, D]
    count = mask.sum(dim=1)                         # [B, 1]
    response_vecs = sum_emb / count.clamp(min=1)    # [B, D]

    # === 处理全零情况，避免 nan ===
    zero_mask = (count.squeeze(1) == 0)
    if zero_mask.any():
        response_vecs[zero_mask] = torch.randn_like(response_vecs[zero_mask]) * 0.01

    return response_vecs

def graph_to_data(G: nx.DiGraph):
    """
    将 NetworkX 的有向图 G 转换为 PyTorch Geometric 的 Data 对象。
    同时返回节点 ID 映射： original_id → index
    """
    node_features = []
    
    for i, node in enumerate(G.nodes):
        feature_vector = G.nodes[node].get('feature_vector', None)
        if feature_vector is None:
            raise ValueError(f"Node {node} has no 'feature_vector'")
        node_features.append(torch.tensor(feature_vector, dtype=torch.float32))

    x = torch.stack(node_features)

    edge_index = []
    edge_list = list(G.edges)
    # 处理无边图
    if not edge_list:
        src, dst = random.sample(list(G.nodes), 2)
        edge_index = torch.tensor([[src], [dst]], dtype=torch.long)

    else:
        for src, dst in edge_list:
            edge_index.append([src, dst])
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()

    data = Data(x=x, edge_index=edge_index)

    return data

class GCNEncoderWithoutPooling(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, output_dim=64, dropout=0.2):
        super().__init__()

        self.device = "cpu"

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.dropout = dropout

        # 第1层：输入 → 隐藏
        self.convs.append(GCNConv(input_dim, hidden_dim))
        self.bns.append(BatchNorm(hidden_dim))

        # 第2层：隐藏 → 隐藏
        self.convs.append(GCNConv(hidden_dim, hidden_dim))
        self.bns.append(BatchNorm(hidden_dim))

        # 第3层：隐藏 → 输出
        self.convs.append(GCNConv(hidden_dim, output_dim))
        self.bns.append(BatchNorm(output_dim))

        self.to(self.device)


    def forward(self, x, edge_index):
        x = x.to(self.device)
        edge_index = edge_index.to(self.device)
        for i, conv in enumerate(self.convs):
            x_res = x
            try:
                x = conv(x, edge_index)

                if torch.isnan(x).any():
                    LOGGER.info(f"[--][GCNEncoder] NaN detected after conv {i}")
                    x = torch.zeros_like(x)

                x = self.bns[i](x)

                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)

                # 残差连接需维度匹配
                if x.shape == x_res.shape:
                    x = x + x_res

                # Clamp 防止极端值
                x = torch.clamp(x, -1e2, 1e2)

            except Exception as e:
                LOGGER.info(f"[--][GCNEncoder] Exception at layer {i}: {e}")
                x = torch.zeros_like(x_res)

        return x


class MLPEncoder(nn.Module):
    def __init__(self, input_dim=156, hidden_dim=128, output_dim=64, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim, output_dim)
        )


    def forward(self, x, edge_index=None):
        # 不需要 edge_index
        return self.net(x)



def load_apiencoder_model(model_path, input_dim=156, hidden_dim=128, output_dim=64, device=None, model_type='gnn'):
    """加载训练好的模型"""
    # 初始化模型结构
    if model_type == 'mlp':
        model = MLPEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim, 
            output_dim=output_dim
        )
    else:
        model = GCNEncoderWithoutPooling(
            input_dim=input_dim,
            hidden_dim=hidden_dim, 
            output_dim=output_dim
        )
    
    # 加载模型权重
    checkpoint = torch.load(model_path, map_location=device)
    
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        LOGGER.info(f"Model loaded from {model_path}")
    else:
        # 如果保存的是直接的状态字典
        model.load_state_dict(checkpoint)
        LOGGER.info(f"Model weights loaded from {model_path}")
    
    model.eval()  # 设置为评估模式
    return model


# 动作编码
def get_action_embedding(graph, model_path, node_input_dim=156, gcn_hidden_dim=128, gcn_output_dim=64, model_type='gnn'):

    device = "cpu"  # 选择设备
    api_encoder = load_apiencoder_model(model_path, node_input_dim, gcn_hidden_dim, gcn_output_dim, device=device, model_type=model_type)
    data_i = graph_to_data(graph)
    edge_index = data_i.edge_index.to(device)
    if edge_index.numel() == 0 or edge_index.ndim < 2 or edge_index.size(1) == 0:
        # 构造空边张量（2, 0）以兼容 GCN
        edge_index = torch.empty((2, 0), dtype=torch.long, device=device)
    with torch.no_grad():
        # GCN 前向传播
        h_nodes = api_encoder(data_i.x.to(device), edge_index)  # → shape: [num_nodes, gcn_output_dim]
    if torch.isnan(h_nodes).any():
        LOGGER.info(f"[--][action_embedding] NaN detected in GCN output")
        sys.exit(1)
    return h_nodes


def get_raw_request(resp: requests.Response) -> str:
    req = resp.request
    # 解析 URL 获取 Host
    parsed = urlparse(req.url)
    host = parsed.netloc
    # 1. 起始行
    raw = f"{req.method} {req.path_url} HTTP/1.1\r\n"
    # 2. 请求头（手动补Host）
    has_host = False
    for k, v in req.headers.items():
        if k.lower() == "host":
            has_host = True
        raw += f"{k}: {v}\r\n"
    # 补全 Host（requests 可能没有）
    if not has_host:
        raw += f"Host: {host}\r\n"
    raw += "\r\n"  # header 与 body 分隔
    # 3. body
    body = req.body
    if body:
        if isinstance(body, bytes):
            raw += body.decode("utf-8", errors="replace")
        else:
            raw += str(body)
    return raw



# 采集索引
def select_index(action_logits):
    action_probs = F.softmax(action_logits, dim=-1) 
    dist = torch.distributions.Categorical(action_probs)
    action = dist.sample()  # 从分布中采样
    log_prob = dist.log_prob(action)
    return action, log_prob

# 采集整数
def select_int(param_output, max_action_value=10):
    mean, log_std = torch.chunk(param_output, 2, dim=-1)
    log_std = torch.clamp(log_std, -20, 2)
    std = torch.exp(log_std) + 1e-6
    mean = torch.clamp(mean, -50, 50)  # 先限制范围，防止softplus输入过大
    mean = torch.nn.functional.softplus(mean).squeeze(-1)  # 再确保正值

    dist = torch.distributions.Normal(mean, std)
    action_continuous = dist.sample()  # 连续值
    log_prob = dist.log_prob(action_continuous)
    # 离散化：四舍五入到最近的整数
    action_discrete = torch.round(action_continuous)
    # 将离散动作限制在动作空间范围内，确保动作在 [0, max_action_value] 范围内
    action_discrete = torch.clamp(action_discrete, min=0, max=max_action_value)
    # 返回 (连续值, 离散值, log_prob)：log_prob 记在连续值上，PPO 重算必须用同一连续值
    # （旧版存储离散值导致重算 log_prob 与采样时不一致——ratio 系统性偏差）
    return action_continuous, action_discrete, log_prob


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


def str_to_md5(input_str: str, encoding: str = 'utf-8') -> str:
    """
    将字符串转换为 MD5 哈希值（32位小写）
    
    参数:
        input_str: 待加密的原始字符串
        encoding: 字符串编码格式，默认 utf-8（可根据需求改为 gbk、gb2312 等）
    
    返回:
        32位小写的 MD5 哈希字符串
    """
    # 1. 创建 MD5 哈希对象
    md5_obj = hashlib.md5()
    
    # 2. 将字符串编码为字节流（MD5 只能处理字节数据）
    byte_data = input_str.encode(encoding=encoding, errors='strict')
    
    # 3. 更新哈希对象（传入字节数据）
    md5_obj.update(byte_data)
    
    # 4. 获取哈希结果（hexdigest() 返回16进制字符串）
    md5_result = md5_obj.hexdigest()
    
    return md5_result


# 判断参数是否属于格式限制参数
def is_format_param(param_name):
    if 'url' in param_name.lower() or 'website' in param_name.lower():
        return 'url'
    if 'mail' in param_name.lower():
        return 'email'
    if 'phone' in param_name.lower() or 'tele' in param_name.lower():
        return 'phone'
    if 'ip' in param_name.lower() or 'mac' in param_name.lower():
        return 'ipaddress'
    if 'date' in param_name.lower() or 'time' in param_name.lower():
        return 'datetime'
    if 'uuid' in param_name.lower():
        return 'uuid'
    if 'card' in param_name.lower() or 'credit' in param_name.lower():
        return 'card'
    if 'postal' in param_name.lower() or 'zipcode' in param_name.lower():
        return 'postal'
    if 'file' in param_name.lower() or 'path' in param_name.lower():
        return 'filepath'
    return None


def resolve_param_pool(param_name, p_info, param_dict, string_list):
    """解析参数的取值池（actor 输出维度与生成期取值必须用同一函数，否则索引错位）。
    优先级：格式化参数专用池 → 自身 param_values → dotted 名回退末段名的池（嵌套叶子
    的值池通常为空，回退到同名裸字段的池，决策 #4）→ 全局 string_list。"""
    format_key = is_format_param(param_name)
    if format_key is not None:
        return PARAM_CONFIG[format_key]
    pool = (p_info or {}).get('param_values') or []
    if not pool and '.' in param_name:
        pool = (param_dict.get(param_name.split('.')[-1]) or {}).get('param_values') or []
    if not pool:
        pool = string_list
    return pool


class SAPPO_Agent(nn.Module):
    def __init__(self, 
                 param_dict, string_list, request_params_dict, request_body_type_dict, 
                 id_obj_map, h_nodes, lstm_hidden_dim=128, lstm_input_dim=192, mlp_hidden_dim=256, 
                 state_dim=128, action_dim=64, param_dim=50, http_response_dim=50,
                 episode_len=128,
                 vocab=None,
                 embedding_layer=None, ab_type=None):
        super().__init__()
        # Check if GPU is available
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.ab_type = ab_type

        # init 
        self.id_obj_map = id_obj_map
        self.h_nodes = h_nodes
        action_num = len(self.h_nodes)
        self.resp_dim = http_response_dim
        self.action_dim = action_dim
        self.param_dim = param_dim
        network_input_dim = self.resp_dim + self.action_dim + self.param_dim + 1

        self.network = nn.Sequential(
            layer_init(nn.Linear(network_input_dim, mlp_hidden_dim)),
            nn.LayerNorm(mlp_hidden_dim),
            nn.ReLU(),
            layer_init(nn.Linear(mlp_hidden_dim, lstm_input_dim)),
            # 最后一层不加LayerNorm，让LSTM处理原始特征
        ).to(device)

        self.lstm_input_dim = lstm_input_dim
        self.lstm_hidden_dim = lstm_hidden_dim

        self.lstm = nn.LSTM(self.lstm_input_dim, self.lstm_hidden_dim)
        for name, param in self.lstm.named_parameters():
            if "bias" in name:
                nn.init.constant_(param, 0)
            elif "weight" in name:
                nn.init.orthogonal_(param, 1.0)

        self.dc_actor = layer_init(nn.Linear(lstm_hidden_dim, action_num), std=0.01).to(self.device)
        self.critic = layer_init(nn.Linear(lstm_hidden_dim, 1), std=1).to(self.device)

        self.request_params_dict = request_params_dict
        self.request_body_type_dict = request_body_type_dict
        self.vocab = vocab
        self.embedding_layer = embedding_layer

        state_action_param_dim = state_dim + action_dim + param_dim

        self.string_list = string_list
        string_num = len(string_list)
        self.param_actor_dict = {}
        self.param_dict = param_dict

        # 纯 path 参数：该参数名在所有操作中的 in 位置都是 path（用于决定是否去掉空值头）
        _in_locs = {}
        for _op, _params in request_params_dict.items():
            for _nm, _pi in _params.items():
                _in_locs.setdefault(_nm, set()).add(_pi.get('in', ''))
        self.path_only_params = {_nm for _nm, _locs in _in_locs.items() if _locs == {'path'}}

        # here
        for k, v in self.param_dict.items():
            is_path = k in self.path_only_params  # path 参数：enum/boolean 不加空值头，string 保留复用头
            if v['type'].lower() == 'string':
                # 取值池与生成期同源（resolve_param_pool：格式化池→自身池→末段名回退→全局池）
                value_len = len(resolve_param_pool(k, v, self.param_dict, string_list))
                #self.param_actor_dict[k] = DiscreteParamActor(state_action_param_dim, value_len).to(self.device)
                # 输出维度：value_len 个真实值 + (非 path)1 个 <NONE>(不带该参数) + 1 个复用响应值
                none_head = 0 if is_path else 1
                self.param_actor_dict[k] = layer_init(nn.Linear(state_action_param_dim, value_len + none_head + 1)).to(self.device)
            elif v['type'].lower() in ['integer', 'number']:
                #self.param_actor_dict[k] = ContinueParamActor(state_action_param_dim).to(self.device)
                self.param_actor_dict[k] = layer_init(nn.Linear(state_action_param_dim, 2)).to(self.device)
            elif v['type'].lower() == 'enum':
                #self.param_actor_dict[k] = DiscreteParamActor(state_action_param_dim, len(v['enum_list'])).to(self.device)
                self.param_actor_dict[k] = layer_init(nn.Linear(state_action_param_dim, len(v['enum_list']) + (0 if is_path else 1))).to(self.device)  # +1 是不带该参数（path 参数无空值头）
            elif v['type'].lower() == 'boolean':
                #self.param_actor_dict[k] = DiscreteParamActor(state_action_param_dim, 2).to(self.device)
                self.param_actor_dict[k] = layer_init(nn.Linear(state_action_param_dim, 2 + (0 if is_path else 1))).to(self.device)  # +1 是不带该参数（path 参数无空值头）
            elif v['type'].lower() == 'array':
                if v['array_type'] == 'string':
                    value_len = len(resolve_param_pool(k, v, self.param_dict, string_list))
                    #self.param_actor_dict[k] = DiscreteParamActor(state_action_param_dim, value_len).to(self.device)
                    # 输出维度：value_len 个真实值 + (非 path)1 个 <NONE>(不带该参数) + 1 个复用响应值
                    none_head = 0 if is_path else 1
                    self.param_actor_dict[k] = layer_init(nn.Linear(state_action_param_dim, value_len + none_head + 1)).to(self.device)
                elif v['array_type'] in ['integer', 'number']:
                    #self.param_actor_dict[k] = ContinueParamActor(state_action_param_dim).to(self.device)
                    self.param_actor_dict[k] = layer_init(nn.Linear(state_action_param_dim, 2)).to(self.device)
                elif v['array_type'] == 'boolean':
                    #self.param_actor_dict[k] = DiscreteParamActor(state_action_param_dim, 2).to(self.device)
                    self.param_actor_dict[k] = layer_init(nn.Linear(state_action_param_dim, 2 + (0 if is_path else 1))).to(self.device)  # +1 是不带该参数（path 参数无空值头）
                else:
                    LOGGER.info('[-] {}, Unexpected array_type:{}'.format(k, v['array_type']))
                    continue
            else:
                LOGGER.info('[-] {}, Unexpected type:{}'.format(k, v['type']))
                continue

        self.episode_len = episode_len

        # env
        self.episodic_return = 0
        self.episodic_length = 0
        self.cover_info = [0] * len(self.h_nodes)
        self.cover_error = [0] * len(self.h_nodes)   # 仅 5xx（bug_count_5xx 口径不变）
        self.cover_4xx = [0] * len(self.h_nodes)     # Q3：4xx 也计数（coverage.json error_count = 4xx+5xx）

        self.param_value_from_resp = {}

        # ---- Q1 缺陷判定表（环境侧知识，per-(操作,字段)，不入 checkpoint）----
        # verdict: {'type': 'POISONED'|'VALUE_BAD'|'REQUIRED_MISSING'}
        self.verdicts = {}
        self.diag_400_run = {}        # action_id -> 连续 400 计数（非 400 归零）
        self.diag_last_step = {}      # action_id -> 上次诊断时的全局步数（冷却用）
        self.diag_step_count = 0      # 全局步数计数
        self.last_params_by_op = {}   # action_id -> 最近一次生成的参数字典（诊断基线复放）
        self._DIAG_REPEAT_400 = 3     # 连续 400 触发消融诊断的阈值
        self._DIAG_COOLDOWN = 50      # 诊断后冷却步数

        # ---- Q2-B 复用门控：per-param 标量 logit，初始 +1（先验偏复用，可被 PPO 学回）----
        self.gate_index = {p: i for i, p in enumerate(self.param_dict)}
        self.gate_logits = nn.Parameter(torch.ones(len(self.param_dict)))

    # ---- Q1/Q2 辅助方法（rollout 与 batch 重算两条路径必须共用，保证 PPO 一致）----

    def _matched_pool(self, param_name):
        """名字匹配的历史响应值池：全路径优先（get_value_from_response 已双存储），末段回退。"""
        pool = self.param_value_from_resp.get(param_name)
        if not pool and '.' in param_name:
            pool = self.param_value_from_resp.get(param_name.split('.')[-1])
        return pool or None

    def _verdict(self, action_id, param_name):
        return self.verdicts.get((action_id, param_name))

    def _verdict_gate_bias(self, action_id, param_name):
        """判定对复用门控的偏置：POISONED 压制复用；VALUE_BAD/REQUIRED_MISSING 鼓励复用。"""
        v = self._verdict(action_id, param_name)
        if v is None:
            return 0.0
        return {'POISONED': -3.0, 'VALUE_BAD': 3.0, 'REQUIRED_MISSING': 3.0}.get(v.get('type'), 0.0)

    def _biased_logits(self, action_id, param_name, p_info, raw_logits):
        """Q1：按判定表给参数头 logit 加偏置。rollout 与 batch 重算都必须走这里——
        偏置是策略分布的一部分，只改采样不改重算会破坏 PPO ratio 的 on-policy 性质。
        按 (action_id, param_name) 查表施加而非烘进共享 actor 权重：同名参数 actor
        跨操作共享，verdict 是操作粒度的，烘焙会跨操作泄漏。"""
        v = self._verdict(action_id, param_name)
        if v is None:
            return raw_logits
        vt = v.get('type')
        bias = torch.zeros_like(raw_logits)
        is_path = param_name in self.path_only_params
        pt = (p_info.get('type') or 'string').lower()
        if pt in ('integer', 'number'):
            # 高斯头 [mean, log_std]：借既有约定近似施加（0=省略、10=复用响应值）
            if vt == 'POISONED':
                bias[0] = -8.0    # mean 偏小 → softplus→≈0 → int==0 → 省略
            elif vt == 'VALUE_BAD':
                bias[0] = 10.0    # mean≈10 → int==10 命中"复用响应值"约定
            elif vt == 'REQUIRED_MISSING':
                bias[0] = 5.0     # 远离 0，必须带值
            return raw_logits + bias
        # 离散头布局：[pool..., (NONE)(非path), (复用)(string/array-string)]
        size = int(raw_logits.shape[-1])
        if pt == 'enum':
            pool_len = len(p_info.get('enum_list') or [])
        elif pt == 'boolean':
            pool_len = 2
        else:  # string / array（标量数组）
            pool_len = size - 1 - (0 if is_path else 1)
        if not is_path and vt == 'POISONED' and pool_len < size:
            bias[pool_len] = 8.0            # NONE 头
        elif not is_path and vt == 'REQUIRED_MISSING' and pool_len < size:
            bias[pool_len] = -8.0           # 压低省略
        elif vt == 'VALUE_BAD' and pt in ('string', 'array') and size - 1 >= 0:
            bias[size - 1] = 3.0            # 复用头（string/array-string 独有）
        return raw_logits + bias

    def _convert_matched(self, raw, p_info):
        """把匹配到的响应字符串值按参数类型转换；失败返回 None（回退生成路径）。"""
        try:
            pt = (p_info.get('type') or 'string').lower()
            if pt == 'integer':
                return int(str(raw).strip())
            if pt == 'number':
                return float(str(raw).strip())
            if pt == 'boolean':
                return 'true' if str(raw).strip().lower() in ('true', '1', 'yes') else 'false'
            if pt == 'array':
                at = (p_info.get('array_type') or 'string').lower()
                if at == 'integer':
                    return [int(str(raw).strip())]
                if at == 'number':
                    return [float(str(raw).strip())]
                return [str(raw)]
            return str(raw)
        except Exception:
            return None


    # history = [(node_id, param_embedding, resp_embedding, is_success_flag), ...]
    def get_obs_from_history(self, history, is_single=True):
        # 如果输入是单个 tuple (node_id, param_emb, resp_emb)
        if isinstance(history, tuple) and len(history) == 4:
            history = [history]  # 转成单步序列
        
        # history 现在一定是 list of tuples
        node_ids, param_embeddings, resp_embeddings, is_success_flag = zip(*history)

        # === 批量取节点嵌入 ===
        a_t_batch = torch.stack([self.h_nodes[idx] for idx in node_ids]).to(self.device)
        
        # === 批量取参数嵌入 ===
        p_t_batch = torch.stack(param_embeddings).to(self.device)
        
        # === 批量取响应嵌入 ===
        o_t_batch = torch.stack(resp_embeddings).to(self.device)

        # === 批量取成功标志 ===
        f_t_batch = torch.stack(is_success_flag).to(self.device)

        # === 拼接 ===
        h_seq = torch.cat([o_t_batch, a_t_batch, p_t_batch, f_t_batch], dim=-1)  # [seq_len, dim]

        if torch.isnan(h_seq).any():
            LOGGER.info(f"[--][BeliefStateEncoder] NaN detected in batch")

        if not is_single:
            obs = h_seq
        else:
            obs = h_seq.squeeze(0) if h_seq.shape[0] == 1 else h_seq
        return obs



    def get_states(self, x, lstm_state, done):
        if x.dim() == 1:
            x = x.unsqueeze(0)
        # x 形状: [seq_len, network_input_dim]  
        # lstm_state: [1, 1, lstm_hidden_dim]  
        # done: [seq_len]
        hidden = self.network(x)  # [seq_len, lstm_input_dim]
        seq_len = hidden.shape[0]

        # LSTM logic
        hidden = hidden.unsqueeze(1)  # [seq_len, 1, lstm_input_dim]
        if done.dim() == 0:
            done = done.unsqueeze(0).repeat(seq_len)
        done = done.unsqueeze(1)  # [seq_len, 1]

        new_hidden = []
        for h, d in zip(hidden, done):
            h, lstm_state = self.lstm(
                h.unsqueeze(0),
                (
                    (1.0 - d).view(1, -1, 1) * lstm_state[0],
                    (1.0 - d).view(1, -1, 1) * lstm_state[1],
                ),
            )
            if self.ab_type == 'lstm':
                lstm_state = (
                    torch.zeros(self.lstm.num_layers, 1, self.lstm.hidden_size).to(self.device),
                    torch.zeros(self.lstm.num_layers, 1, self.lstm.hidden_size).to(self.device),
                )

            new_hidden += [h]  # h: [1, 1, lstm_hidden_dim]
        new_hidden = torch.flatten(torch.cat(new_hidden), 0, 1)  # [seq_len, lstm_hidden_dim]
        return new_hidden, lstm_state

    def get_value(self, x, lstm_state, done):
        hidden, _ = self.get_states(x, lstm_state, done)
        return self.critic(hidden)


    def get_action_and_value(self, x, lstm_state, done, action=None, param_info=None, is_training=True):
        hidden, lstm_state = self.get_states(x, lstm_state, done)
        hidden = hidden.squeeze(0)
        logits = self.dc_actor(hidden)
        
        if is_training:
            probs = torch.distributions.Categorical(logits=logits)
            if action is None:
                is_eval_mode = True
                action = probs.sample()
                
            else:
                is_eval_mode = False
        else:
            is_eval_mode = True
            # 保持探索性
            temperature = 2
            scaled_logits = logits / temperature
            probs = torch.distributions.Categorical(logits=scaled_logits)
            action = probs.sample()


        # 执行模式
        if is_eval_mode:
            action_id = int(action)  # api id

            # wordpress delete
            if len(self.h_nodes) == 216 and action_id == 144:
                action_id = 145

            action_embedding = self.h_nodes[action_id].to(self.device)
            param_dict = {}
            out_param_info = {}  # { param_name: {'value': Tensor, 'logp': Tensor} }

            for param_name in self.request_params_dict[action_id]:
                p_info = self.param_dict[param_name]
                is_path = param_name in self.path_only_params

                # 参数嵌入 50维
                if self.ab_type == 'sappo':
                    param_embedding = torch.zeros(50, device=self.device)
                else:
                    param_embedding = get_json_embeddings([param_dict], self.vocab, self.embedding_layer)[0].to(self.device)
                param_actor_input = torch.cat([hidden, action_embedding, param_embedding])

                param_type = p_info['type'].lower()
                matched = self._matched_pool(param_name)
                verdict = self._verdict(action_id, param_name)

                # ---- Q2-A：path 参数确定性复用（机制保证精确标识符；不入 out_param_info
                #      → param_masks=0 → 不参与 PPO loss，logp 恒 0、ratio 恒 1 无梯度）----
                if is_path and matched:
                    value = self._convert_matched(random.choice(list(matched)), p_info)
                    if value is not None:
                        param_dict[param_name] = value
                        # mechanical 条目：logp 恒 0 常数 → ratio 恒 1 无梯度；入表是为了
                        # batch 重算时 step_param_dict 完整（param_embedding 依赖已生成参数）
                        out_param_info[param_name] = {
                            'value': torch.tensor(0.0), 'logp': torch.tensor(0.0),
                            'value_in_param': value, 'mechanical': True}
                        continue

                # ---- Q2-B：非 path 参数的两阶段复用门控（匹配池非空且未判 POISONED）----
                gate_gen_logp = 0.0
                gate_active = False
                if (not is_path) and matched and not (verdict and verdict.get('type') == 'POISONED'):
                    gate_active = True
                    gate_logit = self.gate_logits[self.gate_index[param_name]] \
                        + self._verdict_gate_bias(action_id, param_name)
                    reuse_prob = float(torch.sigmoid(gate_logit))
                    if random.random() < reuse_prob:
                        # 复用：logp = logσ(g) − log|M|（池内均匀选择与策略权重无关，
                        # 重算时用快照的 |M|，与 rollout 一致）
                        value = self._convert_matched(random.choice(list(matched)), p_info)
                        if value is not None:
                            logp = math.log(max(reuse_prob, 1e-9)) - math.log(len(matched))
                            param_dict[param_name] = value
                            out_param_info[param_name] = {
                                'value': torch.tensor(0.0), 'logp': torch.tensor(logp),
                                'value_in_param': value, 'gate': True, 'choice': 'reuse',
                                'pool_size': len(matched)}
                            continue
                    else:
                        gate_gen_logp = math.log(max(1.0 - reuse_prob, 1e-9))

                # ---- 生成路径：actor + Q1 判定偏置（rollout 与重算共用 _biased_logits）----
                raw_logits = self.param_actor_dict[param_name](param_actor_input)
                biased = self._biased_logits(action_id, param_name, p_info, raw_logits)
                if gate_active and param_type in ('string', 'array'):
                    # 复用语义已归门控，生成分支屏蔽复用头（string/array 的复用头是最后索引）
                    biased = biased.clone()
                    biased[-1] = -1e9
                if param_type == 'array':
                    array_type = p_info['array_type'].lower()
                    if array_type == 'string':
                        param_probs = biased
                        param_value, param_log_prob = select_index(param_probs)
                        idx = int(param_value)
                        pool = resolve_param_pool(param_name, p_info, self.param_dict, self.string_list)
                        base_len = len(pool)
                        if idx < base_len:
                            value = [pool[idx]]
                        elif idx == base_len and not is_path:
                            value = [NONE_TOKEN]  # 不带该参数
                        else:
                            # 复用响应值；复用不到→带空值(['']，env_step 不再省略它)
                            if self.param_value_from_resp.get(param_name):
                                value = [random.choice(list(self.param_value_from_resp.get(param_name)))]
                            elif is_path:
                                # path 的 string 数组：复用不到就回退随机非空串，绝不产生空路径段
                                value = [random.choice(self.string_list)] if self.string_list else ['x']
                            else:
                                value = ['']
                    elif array_type in ['integer', 'number']:
                        param_output = biased
                        param_cont, param_value, param_log_prob = select_int(param_output)
                        if int(param_value) == 10 and self.param_value_from_resp.get(param_name):
                            try:
                                value = [int(random.choice(list(self.param_value_from_resp.get(param_name))))]
                            except:
                                value = [10]
                        else:
                            value = [int(param_value)]
                    elif array_type == 'boolean':
                        param_probs = biased
                        param_value, param_log_prob = select_index(param_probs)
                        #value = ['true' if int(param_value) == 1 else 'false']
                        if is_path:
                            # path 的 boolean 数组无空值头：0->true, 1->false
                            bool_v = 'true' if int(param_value) == 0 else 'false'
                        elif int(param_value) == 1:
                            bool_v = 'true'
                        elif int(param_value) == 2:
                            bool_v = 'false'
                        else:
                            bool_v = ''
                        value = [bool_v]
                elif param_type == 'boolean':
                    param_probs = biased
                    param_value, param_log_prob = select_index(param_probs)
                    #value = 'true' if int(param_value) == 1 else 'false'
                    if is_path:
                        # path 的 boolean 无空值头：0->true, 1->false
                        value = 'true' if int(param_value) == 0 else 'false'
                    elif int(param_value) == 1:
                        value = 'true'
                    elif int(param_value) == 2:
                        value = 'false'
                    else:
                        value = ''
                elif param_type == 'enum':
                    param_probs = biased
                    param_value, param_log_prob = select_index(param_probs)
                    try:
                        value = p_info['enum_list'][int(param_value)]
                    except:
                        # path 的 enum 无空值头，兜底取第一个枚举值，绝不空
                        value = p_info['enum_list'][0] if (is_path and p_info['enum_list']) else ''
                elif param_type in ['integer', 'number']:
                    param_output = biased
                    param_cont, param_value, param_log_prob = select_int(param_output)
                    if int(param_value) == 10 and self.param_value_from_resp.get(param_name):
                        try:
                            value = int(random.choice(list(self.param_value_from_resp.get(param_name))))
                        except:
                            value = 10
                    else:
                        value = int(param_value)
                elif param_type == 'string':
                    param_probs = biased
                    param_value, param_log_prob = select_index(param_probs)
                    idx = int(param_value)
                    pool = resolve_param_pool(param_name, p_info, self.param_dict, self.string_list)
                    base_len = len(pool)
                    if idx < base_len:
                        value = pool[idx]
                    elif idx == base_len and not is_path:
                        value = NONE_TOKEN  # 不带该参数
                    else:
                        # 复用响应值；复用不到→带空值(''，env_step 不再省略它)
                        if self.param_value_from_resp.get(param_name):
                            value = random.choice(list(self.param_value_from_resp.get(param_name)))
                        elif is_path:
                            # path 的 string：复用不到就回退随机非空串，绝不产生空路径段
                            value = random.choice(self.string_list) if self.string_list else 'x'
                        else:
                            value = ''
                param_dict[param_name] = value
                # 高斯头的 'value' 存连续采样值（log_prob 的对象）；离散取值走 value_in_param
                stored_value = param_cont if param_type in ('integer', 'number') else param_value
                entry = {
                    'value': stored_value,
                    'logp': param_log_prob + gate_gen_logp,  # 门控"生成分支"的 logp 并入联合 logp
                    'value_in_param': value
                }
                if gate_active:
                    entry.update({'gate': True, 'choice': 'gen', 'pool_size': len(matched)})
                out_param_info[param_name] = entry
            return action, probs.log_prob(action), probs.entropy(), self.critic(hidden), lstm_state, param_dict, out_param_info


        # 评估模式，需要支持批量处理
        else:
            B = len(param_info)

            action_ids = action.int().tolist() 
            all_param_dict = []
            all_out_param_info = []

            for i in range(B):
                action_id = action_ids[i]

                # wordpress delete
                if len(self.h_nodes) == 216 and action_id == 144:
                    action_id = 145

                action_embedding = self.h_nodes[action_id].to(self.device)

                step_param_dict = {}
                step_out_param_info = {}

                for param_name in self.request_params_dict[action_id]:
                    pi = param_info[i].get(param_name)
                    if pi is None:
                        # Q2-A：机制决定取值的参数（path 确定性复用），无策略梯度，跳过重算
                        continue
                    value_tensor = pi["value"]

                    p_info = self.param_dict[param_name]

                    # 参数嵌入 50维
                    if self.ab_type == 'sappo':
                        param_embedding = torch.zeros(50, device=self.device)
                    else:
                        param_embedding = get_json_embeddings([step_param_dict], self.vocab, self.embedding_layer)[0].to(self.device)
                    param_actor_input = torch.cat([hidden[i], action_embedding, param_embedding])

                    param_type = p_info['type'].lower()
                    array_type = p_info['array_type'].lower()

                    if pi.get('mechanical'):
                        # Q2-A 机制决定取值的参数：logp 恒 0，仅供 param_embedding 完整
                        step_param_dict[param_name] = pi["value_in_param"]
                        step_out_param_info[param_name] = {
                            'value': pi["value"], 'logp': torch.tensor(0.0),
                            'value_in_param': pi["value_in_param"]}
                        continue

                    if pi.get('gate'):
                        # Q2-B 门控参数：重算 = 门控项 (+ 生成分支的 actor 项)
                        g_logit = self.gate_logits[self.gate_index[param_name]] \
                            + self._verdict_gate_bias(action_id, param_name)
                        reuse_prob = torch.sigmoid(g_logit)
                        if pi.get('choice') == 'reuse':
                            # 池内均匀选择与策略无关，用快照 |M|
                            log_prob = torch.log(reuse_prob.clamp_min(1e-9)) - math.log(pi['pool_size'])
                            step_param_dict[param_name] = pi["value_in_param"]
                            step_out_param_info[param_name] = {
                                'value': value_tensor, 'logp': log_prob,
                                'value_in_param': pi["value_in_param"]}
                            continue
                        # choice == 'gen'：actor 项按 rollout 时的状态计算（复用头屏蔽 + 判定偏置），
                        # 再叠加门控"生成分支" logp
                        raw_logits = self.param_actor_dict[param_name](param_actor_input)
                        logits = self._biased_logits(action_id, param_name, p_info, raw_logits)
                        if param_type in ('string', 'array'):
                            logits = logits.clone()
                            logits[-1] = -1e9
                        if param_type in ["boolean", "enum", "string"] or (param_type == "array" and array_type in ["string", "boolean"]):
                            dist = torch.distributions.Categorical(F.softmax(logits, dim=-1))
                            actor_logp = dist.log_prob(value_tensor)
                        elif param_type in ["integer", "number"] or (param_type == "array" and array_type in ["integer", "number"]):
                            mean, log_std = torch.chunk(logits, 2, dim=-1)
                            log_std = torch.clamp(log_std, -20, 2)
                            std = torch.exp(log_std) + 1e-6
                            mean = torch.clamp(mean, -50, 50)
                            mean = torch.nn.functional.softplus(mean).squeeze(-1)
                            dist = torch.distributions.Normal(mean, std)
                            actor_logp = dist.log_prob(value_tensor)
                        else:
                            actor_logp = torch.tensor(0.0)
                        log_prob = torch.log((1 - reuse_prob).clamp_min(1e-9)) + actor_logp
                        step_param_dict[param_name] = pi["value_in_param"]
                        step_out_param_info[param_name] = {
                            'value': value_tensor, 'logp': log_prob,
                            'value_in_param': pi["value_in_param"]}
                        continue

                    # 非门控参数：actor logit 必须经过与 rollout 相同的判定偏置（PPO on-policy 一致性）
                    raw_logits = self.param_actor_dict[param_name](param_actor_input)
                    logits = self._biased_logits(action_id, param_name, p_info, raw_logits)

                    if param_type in ["boolean", "enum", "string"] or (param_type == "array" and array_type in ["string", "boolean"]):
                        action_probs = F.softmax(logits, dim=-1) 
                        dist = torch.distributions.Categorical(action_probs)
                        log_prob = dist.log_prob(value_tensor)

                    elif param_type in ["integer", "number"] or (param_type == "array" and array_type in ["integer", "number"]):
                        param_output = logits
                        mean, log_std = torch.chunk(param_output, 2, dim=-1)
                        log_std = torch.clamp(log_std, -20, 2)
                        std = torch.exp(log_std) + 1e-6
                        mean = torch.clamp(mean, -50, 50)  # 先限制范围，防止softplus输入过大
                        mean = torch.nn.functional.softplus(mean).squeeze(-1)  # 再确保正值
                        dist = torch.distributions.Normal(mean, std)
                        log_prob = dist.log_prob(value_tensor)

                    step_param_dict[param_name] = pi["value_in_param"]    
                    step_out_param_info[param_name] = {
                        'value': value_tensor,
                        'logp': log_prob,
                        'value_in_param': pi["value_in_param"]
                    }

                all_param_dict.append(step_param_dict)
                all_out_param_info.append(step_out_param_info)

            return action, probs.log_prob(action), probs.entropy(), self.critic(hidden), lstm_state, all_param_dict, all_out_param_info
        

    '''
    param_dict = {
        param_name : param_value
    }
    '''
    def _send_request(self, action_id, param_dict):
        """构造并发送 HTTP 请求（env_step 主请求与 Q1 诊断变体共用）。
        返回 (status_code, resp_json, response, url)；网络异常时 status_code=400。"""
        global MAIN_URL

        api_info = self.id_obj_map[action_id]

        path = api_info['path']
        method = api_info['method'].lower()
        url = MAIN_URL.strip('/') + path

        # 解析参数
        header_param = {}
        query_param = {}
        path_param = {}
        body_param = {}

        have_body_array = False
        body_array_root = False       # 整个 body 是根级对象数组（bodyarray[].field 叶子）
        body_entries = []             # (dotted 名, value)：组装时还原嵌套结构

        for param_name, param_value in param_dict.items():
            try:
                param_in = self.request_params_dict[action_id][param_name]['in']
            except Exception as e:
                LOGGER.info('[-] param_in error: {}'.format(e))
                param_in = 'body'

            # 不带该参数：仅显式哨兵 <NONE>（字符串）与数字 0 触发省略；
            # 空串 '' / [''] 表示"带参数但值为空"，不再省略
            if param_in != 'path' and param_value in (NONE_TOKEN, [NONE_TOKEN], 0, [0]):
                continue

            if param_in == 'header':
                header_param[param_name] = param_value
            elif param_in == 'query':
                query_param[param_name] = param_value
            elif param_in == 'path':
                path_param[param_name] = param_value
            elif param_in == 'body':
                if self.request_params_dict[action_id].get(param_name, {}).get('body_array_root'):
                    # 根级对象数组的叶子：统一交给组装器还原 [ {...} ]
                    body_array_root = True
                    body_entries.append((param_name, param_value))
                elif not have_body_array:
                    if '.bodyarray' in param_name:
                        # 根级标量数组：value 本身就是整个 body（旧约定不变）
                        body_param = param_value
                        have_body_array = True
                    else:
                        # dotted 叶子（顶层无点号的叶子组装后仍是平 dict，兼容 urlencoded）
                        body_entries.append((param_name, param_value))

        # 组装 body：dotted 叶子 → 嵌套结构；子对象叶子全 NONE 则整体省略（_prune_empty）
        if body_entries and not have_body_array:
            if body_array_root:
                body_param = _assemble_root_array_body(body_entries)
            else:
                body_param = _assemble_body_param(body_entries)

        for param_name, param_value in path_param.items():
            url = url.replace('{' + param_name + '}', str(param_value))

        try:
            if method in ['get', 'delete', 'options']:
                response = requests.request(method=method, url=url, params=query_param, headers=header_param, timeout=20)
            elif method in ['post', 'put', 'patch']:
                if self.request_body_type_dict[action_id] == 'urlencoded':
                    header_param['Content-Type'] = 'application/x-www-form-urlencoded'
                    response = requests.request(method=method, url=url, params=query_param, data=body_param, headers=header_param, timeout=10)
                else:
                    header_param['Content-Type'] = 'application/json'
                    response = requests.request(method=method, url=url, params=query_param, json=body_param, headers=header_param, timeout=10)

            status_code = response.status_code
            try:
                resp_json = response.json()
            except:
                resp_json = {}
        except Exception as e:
            LOGGER.info('[-] send_request except: {}, url:{}'.format(e, url))
            status_code = 400
            resp_json = {}
            response = None
        return status_code, resp_json, response, url

    # ---- Q1 缺陷归因（消息解析 + ddmin 消融；诊断在 env_step 内同步完成，对 PPO 完全透明）----

    def _parse_field_messages(self, resp_json):
        """从 4xx 响应体提取 (字段名, 判定类型)。支持 bean-validation 的 'field - reason' 格式；
        'must not be null/blank' → REQUIRED_MISSING，其余 → VALUE_BAD。"""
        out = []
        texts = []

        def walk(o):
            if isinstance(o, dict):
                for v in o.values():
                    walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)
            elif isinstance(o, str):
                texts.append(o)

        walk(resp_json)
        for t in texts:
            for m in re.finditer(r'([A-Za-z_][A-Za-z0-9_]{1,40})\s+-\s+(.{5,120})', t):
                field, reason = m.group(1), m.group(2)
                if re.search(r'must not be (null|blank|empty)', reason, re.I):
                    out.append((field, 'REQUIRED_MISSING'))
                else:
                    out.append((field, 'VALUE_BAD'))
        return out

    def _match_body_param(self, action_id, field_name):
        """把消息里的字段名映射到该操作的 body 参数（精确匹配，其次 dotted 叶子末段）。"""
        params = self.request_params_dict.get(action_id, {})
        if field_name in params and params[field_name].get('in') == 'body':
            return field_name
        for p, info in params.items():
            if info.get('in') == 'body' and '.' in p and p.split('.')[-1] == field_name:
                return p
        return None

    def _omit_token(self, param_name):
        """该字段的"省略"哨兵：整数类用 0，其余用 <NONE>（env_step 的省略判定对二者都生效）。"""
        p_info = self.param_dict.get(param_name, {})
        pt = (p_info.get('type') or 'string').lower()
        if pt in ('integer', 'number'):
            return 0
        if pt == 'array':
            return [NONE_TOKEN]
        return NONE_TOKEN

    def _parse_reference_chain(self, resp_json):
        """从 Jackson 反序列化错误消息提取被拒绝的字段：
        '...(through reference chain: market.dto.CartItemDTO["_links"])' → ['_links']。
        直接遍历 resp_json 的字符串值（requests 解析后反斜杠已去除），匹配 ["field"]。
        这类错误虽是 5xx，但字段名被精确点名——是 spec↔服务端结构不匹配
        （如 HATEOAS _links 对象数组，服务端 DTO 无此结构），可安全归因。"""
        out = []
        texts = []

        def walk(o):
            if isinstance(o, dict):
                for v in o.values():
                    walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)
            elif isinstance(o, str):
                texts.append(o)

        walk(resp_json)
        for t in texts:
            out.extend(re.findall(r'\["([A-Za-z_][A-Za-z0-9_]*)"\]', t))
        return out

    def _diagnose_4xx(self, action_id, status_code, resp_json):
        """400 归因：先零成本的消息解析，连续 400 且消息不点名时做 ddmin 消融。
        另处理 5xx 中 Jackson reference-chain 点名的字段（spec↔服务端结构不匹配）。
        判定写入 self.verdicts[(action_id, param_name)]，经 _biased_logits 影响后续采样；
        诊断请求不产生 PPO transition、不计覆盖、不进 bug 表。"""
        # 冷却检查
        last = self.diag_last_step.get(action_id, -10 ** 9)
        if self.diag_step_count - last < self._DIAG_COOLDOWN:
            return
        if not self.request_params_dict.get(action_id):
            return

        # 0) 5xx 中的 Jackson 字段级拒绝：reference chain 精确点名 → 直接归因
        #    （嵌套根字段 POISON 整棵子树；标量字段按 VALUE_BAD 处理——值格式错而非字段多余）
        if status_code >= 500:
            fields = self._parse_reference_chain(resp_json)
            resolved = {}
            for field_name in fields:
                for p, info in self.request_params_dict[action_id].items():
                    if info.get('in') != 'body':
                        continue
                    # 根段与叶子名都要剥掉数组段后缀 '_links[].name' 的根是 '_links' 而非 '_links[]'
                    root = p.split('.')[0].replace(ARRAY_SEG, '')
                    base = p.replace(ARRAY_SEG, '')
                    if p == field_name or base == field_name:
                        resolved.setdefault(p, 'VALUE_BAD')       # 标量字段：值格式错
                    elif root == field_name and '.' in p:
                        resolved.setdefault(p, 'POISONED')        # 嵌套子树：字段结构被服务端拒绝
            if resolved:
                for target, kind in resolved.items():
                    self.verdicts[(action_id, target)] = {'type': kind}
                self.diag_last_step[action_id] = self.diag_step_count
                LOGGER.info('[diagnose] op {} Jackson 链归因: {}'.format(action_id, resolved))
            return

        if status_code == 400:
            self.diag_400_run[action_id] = self.diag_400_run.get(action_id, 0) + 1
        else:
            self.diag_400_run[action_id] = 0
            return

        # 1) 消息点名归因（零成本）
        named = self._parse_field_messages(resp_json)
        resolved = {}
        for field_name, kind in named:
            target = self._match_body_param(action_id, field_name)
            if target and target not in resolved:
                resolved[target] = kind
        if resolved:
            for target, kind in resolved.items():
                self.verdicts[(action_id, target)] = {'type': kind}
            self.diag_last_step[action_id] = self.diag_step_count
            LOGGER.info('[diagnose] op {} 消息归因: {}'.format(action_id, resolved))
            return

        # 2) 消融诊断：连续 400 且消息不点名（未知字段拒绝类，如 blog albums）
        if self.diag_400_run[action_id] < self._DIAG_REPEAT_400:
            return
        last_params = self.last_params_by_op.get(action_id) or {}
        body_entries = [(p, v) for p, v in last_params.items()
                        if self.request_params_dict[action_id].get(p, {}).get('in') == 'body'
                        and v not in (NONE_TOKEN, [NONE_TOKEN], 0, [0])]
        if len(body_entries) < 2:
            self.diag_last_step[action_id] = self.diag_step_count
            return  # 单字段 400 无消融空间（消息归因也失败），冷却后重试

        present = [p for p, _ in body_entries]
        base_map = dict(body_entries)

        def test_config(omit_set):
            """发送"omit_set 中的字段被省略"的变体，返回状态码。"""
            variant = dict(base_map)
            for f in omit_set:
                variant[f] = self._omit_token(f)
            full = dict(last_params)
            full.update(variant)
            st, _, _, _ = self._send_request(action_id, full)
            return st

        # 基线复放确认（防瞬时状态污染判定）
        if test_config(set()) != 400:
            self.diag_400_run[action_id] = 0
            return

        poisoned = self._ddmin_poison_fields(present, test_config)
        for f in poisoned:
            self.verdicts[(action_id, f)] = {'type': 'POISONED'}
        self.diag_last_step[action_id] = self.diag_step_count
        self.diag_400_run[action_id] = 0
        if poisoned:
            LOGGER.info('[diagnose] op {} 消融定位毒字段: {}'.format(action_id, sorted(poisoned)))

    def _ddmin_poison_fields(self, present, test_config):
        """定位毒字段：先验证"全部省略"可行（works = 状态非 400，即反序列化通过），
        再逐字段加回、仍可行则该字段非毒。收敛到的省略集 = 每个成员单独致 400 的
        最小毒字段集。语义是"毒字段的存在本身导致 400"（值无关），对任意取值稳定。"""
        def works(omit_set):
            return test_config(omit_set) != 400

        # 全省略仍 400：400 不是未知字段拒绝引起（如必填校验），消融无法归因，放弃
        if not works(set(present)):
            return set()

        found = set(present)
        changed = True
        while changed and found:
            changed = False
            for f in sorted(found):
                smaller = found - {f}
                if works(smaller):
                    found = smaller   # 该字段加回后仍可行 → 非毒，从省略集移出
                    changed = True
                    break
        return found


    def env_step(self, action_id, param_dict, eval_mode=False):
        api_info = self.id_obj_map[action_id]
        method = api_info['method'].lower()
        path = api_info['path']

        status_code, resp_json, response, url = self._send_request(action_id, param_dict)
        self.diag_step_count += 1
        self.last_params_by_op[action_id] = dict(param_dict)

        try:
            # 收集响应参数值（仅主请求；Q1 诊断变体不污染取值池）
            get_value_from_response(resp_json, self.param_value_from_resp)
        except Exception:
            pass

        # Web 集成：暂存本次状态码供外层进度输出使用（不改返回值签名）
        self.last_status_code = status_code

        LOGGER.info('[env_step] action_id: {}, {} {} {}'.format(int(action_id), method, path, status_code))

        # ---- Q1 缺陷归因：4xx 时更新判定表（消息解析 / 消融诊断），对 PPO 完全透明 ----
        try:
            self._diagnose_4xx(action_id, status_code, resp_json)
        except Exception as e:
            LOGGER.info('[-] diagnose error: {}'.format(e))

        is_already_covered = self.cover_info[action_id] > 0
        is_already_error = self.cover_error[action_id] > 0
        is_successful = status_code >= 200 and status_code < 300
        if not is_successful and 400 <= status_code < 500:
            # Q3：4xx 计入错误统计（对齐基线口径）；bug 统计口径不变，仍只有 5xx 入 bugs 表
            self.cover_4xx[action_id] += 1

        # 计算参数嵌入
        param_embedding = get_json_embeddings([param_dict], self.vocab, self.embedding_layer)[0]
        resp_embedding = get_json_embeddings([resp_json], self.vocab, self.embedding_layer)[0]
        raw_request = ''


        if response is not None:
            raw_request = get_raw_request(response)
            with open('http.log', 'a') as f:
                f.write('==================== {} ======================\n'.format(str(action_id)))
                f.write('raw_request: {}\n'.format(raw_request))
                f.write('status_code: {}\n'.format(str(status_code)))
                f.write('resp_json: {}\n'.format(str(resp_json)))

        if is_successful:
            #raw_request = get_raw_request(response)
            # 计算参数嵌入
            is_success_flag = torch.tensor([1.0]) 
            self.cover_info[action_id] += 1

            if is_already_covered:
                reward = -1
            else:
                reward = 3
        
        else:
            is_success_flag = torch.tensor([0.0]) 
            if is_already_covered:
                reward = -1
            else:
                if status_code in [400, 403, 404, 405, 408]:
                    reward = -0.1
                elif status_code >= 500:
                    self.cover_error[action_id] += 1
                    if not is_already_error:
                        reward = 1

                        try:
                            raw = get_raw_request(response)
                            file_name = str_to_md5(raw)
                            with open('./tmp/{}'.format(file_name), 'w') as f:
                                f.write(raw)
                            # Web 集成：结构化 bug 记录（主进程单线程写，无需加锁），含响应便于复现验证
                            try:
                                bug_resp_headers = dict(response.headers)
                                bug_resp_body = response.text[:4096]
                            except Exception:
                                bug_resp_headers, bug_resp_body = {}, ''
                            _append_jsonl(BUGS_FILE, {
                                'source': 'sappo',
                                'md5': file_name,
                                'status_code': status_code,
                                'action_id': int(action_id),
                                'method': method.upper(),
                                'url': url,
                                'raw_request': raw,
                                'response_headers': bug_resp_headers,
                                'response_body': bug_resp_body,
                            })
                        except:
                            pass
                    else:
                        reward = -0.5

                elif status_code == 401:
                    reward = -0.5
                else:
                    reward = 0

        next_history = (action_id, param_embedding, resp_embedding, is_success_flag)
        next_obs = self.get_obs_from_history(next_history)
        info = {}

        if not eval_mode:
            if self.cover_info[action_id] >= EPISODE_LENGTH_MULTIPLIER:
                LOGGER.info('action {} till max multiplier, episode done.'.format(action_id))
                done = 1.0
            else:
                done = 0.0

            self.episodic_return += reward
            self.episodic_length += 1

            
            if done == 1 or self.episodic_length == self.episode_len:
                info = {
                    "episode_return": self.episodic_return,
                    "episode_length": self.episodic_length
                }
                self.episodic_length = 0
                self.episodic_return = 0
                self.cover_info = [0] * len(self.h_nodes)
                self.cover_error = [0] * len(self.h_nodes)
                self.cover_4xx = [0] * len(self.h_nodes)
        else:
            done = 0.0
        

        return next_obs, reward, done, raw_request, info


    # 重置环境
    def env_reset(self):
        LOGGER.info('[env_reset] start')

        # 清理 episode 状态
        self.episodic_return = 0
        self.episodic_length = 0
        self.cover_info = [0] * len(self.h_nodes)
        self.cover_error = [0] * len(self.h_nodes)

        # === 构造“空观测” ===
        resp_emb = torch.zeros(self.resp_dim)
        action_emb = torch.zeros(self.action_dim)
        param_emb = torch.zeros(self.param_dim)
        success_flag = torch.tensor([0.0])

        next_obs = torch.cat([resp_emb, action_emb, param_emb, success_flag]).to(self.device)

        LOGGER.info('[env_reset] done')
        return next_obs




if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--oas_file", type=str, required=True)
    parser.add_argument("--max_time", type=int, default=3600)
    parser.add_argument("--ab_type", type=str, default='')
    parser.add_argument("--model_path", type=str, default='')
    parser.add_argument("--base_url", type=str, default='')
    parser.add_argument("--llm_dict", type=str, default='',
                        help='LLM 预设值字典文件（{操作: {参数名: [值列表]}}），可选。'
                             '指定后 string 参数的取值池用字典中的语义值；不指定则维持现有逻辑。')
    parser.add_argument("--mode", type=str, default='', choices=['', 'train', 'eval'],
                        help='train=边测试边训练（在线 RL，DeepREST 式）；eval=仅评估+模糊测试。'
                             '缺省时按旧语义推断：传了 --model_path 为 eval，否则为 train。'
                             'train 模式下若传 --model_path 则热启动继续训练。')

    args = parser.parse_args()


    # init
    oas_file = args.oas_file
    max_time = args.max_time
    ab_type = args.ab_type
    model_path = args.model_path
    base_url = args.base_url
    llm_dict = args.llm_dict
    run_mode = args.mode or ('eval' if model_path else 'train')


    tmp_dir = './tmp'
    os.makedirs(tmp_dir, exist_ok=True)


    LOGGER.info('gpu: {}'.format(torch.cuda.is_available()))

    word2vec_output_file = "./glove.6B.50d.word2vec.txt"
    embedding_model = KeyedVectors.load_word2vec_format(word2vec_output_file, binary=False)

    vocab, embedding_layer = build_vocab_and_embedding(embedding_model, embedding_dim=50)

    # === 加载 OAS 文档并建图 ===
    with open(oas_file, "r") as f:
        oas = json.load(f)

    # Web 集成：覆盖目标服务地址（建图前改写 servers，MAIN_URL 随之生效）
    if base_url:
        oas["servers"] = [{"url": base_url}]

    # 建图
    G, id_obj_map, request_params_dict, all_param_dict, string_list, request_body_type_dict = build_operation_dependency_graph(oas, embedding_model)
    view_graph(G)

    # 可选：LLM 预设值字典（{操作: {参数名: [值列表]}}）——把语义值合并进 string 参数的取值池
    # DeepREST 按 (操作, 参数名) 取值且不拆逗号；我们 actor 按参数名共享，故跨操作合并，
    # 但需拆逗号拼接串并按参数名类型过滤，避免 GPT4All 幻觉值（如 createdAt 里出现 "p@ssword123"）
    if llm_dict and os.path.exists(llm_dict):
        try:
            import re as _re
            _date_re = _re.compile(r'^\d{4}-\d{2}-\d{2}')
            with open(llm_dict, "r", encoding="utf-8") as f:
                llm_data = json.load(f)
            merged = 0
            for _op_key, _params in llm_data.items():
                for _pname, _vals in (_params or {}).items():
                    if _pname not in all_param_dict or not isinstance(_vals, list):
                        continue
                    _t = all_param_dict[_pname].get('type', '').lower()
                    _at = all_param_dict[_pname].get('array_type', '').lower()
                    # 只对 string / array-of-string 生效（这些才用 param_values 作取值池）
                    if _t != 'string' and not (_t == 'array' and _at == 'string'):
                        continue
                    # 拆逗号拼接串（"Album1, Album2, Album3" → 三个值），去空
                    _clean = set()
                    for _v in _vals:
                        for _part in str(_v).split(','):
                            _part = _part.strip()
                            if _part:
                                _clean.add(_part)
                    # 日期型参数名（*At / *date / *time / created / updated 等）只保留 ISO 日期值
                    _nl = _pname.lower()
                    if ('date' in _nl or 'time' in _nl or _nl.endswith('at')
                            or 'created' in _nl or 'updated' in _nl or 'published' in _nl):
                        _clean = {v for v in _clean if _date_re.match(v)}
                    _cur = set(all_param_dict[_pname].get('param_values') or [])
                    all_param_dict[_pname]['param_values'] = list(_cur | _clean)
                    merged += 1
            LOGGER.info('llm_dict merged: {} params from {}'.format(merged, llm_dict))
        except Exception as e:
            LOGGER.info('[-] llm_dict load failed: {}'.format(e))

    # 获取动作嵌入
    if ab_type == 'gnn':
        apiencoder_model_path = './mlp_models/best_model.pth'
        model_type = 'mlp'
    else:
        apiencoder_model_path = './gcn_models/best_model.pth'
        model_type = 'gnn'
    h_nodes = get_action_embedding(G, apiencoder_model_path, model_type=model_type)

    # 线程池（你可以调大 workers）
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=10)

    # config
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_steps = EPISODE_LENGTH_MULTIPLIER * len(h_nodes)  # deeprest
    # Rouded to the closest multiple of the mini batch size of PPO
    if num_steps % PPO_MINIBATCH != 0:
        num_steps = num_steps - (num_steps % PPO_MINIBATCH) + PPO_MINIBATCH
    state_dim = 128
    action_dim = 64
    param_dim = 50
    obs_dim = param_dim + action_dim + param_dim + 1

    gae_gamma = 0.99
    gae_lam = 0.95
    clip_ratio = 0.2

    update_epochs = 10

    # ablation
    if ab_type == 'lstm':
        agent_ab_type = 'lstm'
    elif ab_type == 'sappo':
        agent_ab_type = 'sappo'
    else:
        agent_ab_type = None

    # SA-PPO agent
    agent = SAPPO_Agent(
        state_dim=state_dim, action_dim=action_dim, param_dim=param_dim, lstm_hidden_dim=128, lstm_input_dim=192, mlp_hidden_dim=256, 
        param_dict=all_param_dict, string_list=string_list, request_params_dict=request_params_dict, request_body_type_dict=request_body_type_dict,
        id_obj_map=id_obj_map, h_nodes=h_nodes, 
        episode_len=num_steps,
        vocab=vocab,
        embedding_layer=embedding_layer, ab_type=agent_ab_type
    ).to(device)


    if run_mode == 'eval':
        # 加载模型
        checkpoint = torch.load(model_path, map_location=device)
        # strict=False：复用门控 gate_logits 是新增参数，旧 checkpoint 缺失时保持先验初值
        agent.load_state_dict(checkpoint["agent_state_dict"], strict=False)
        agent.eval()

        # start
        next_obs = agent.env_reset()
        next_done = torch.tensor(0.0, device=device)
        next_lstm_state = (
            torch.zeros(agent.lstm.num_layers, 1, agent.lstm.hidden_size).to(device),
            torch.zeros(agent.lstm.num_layers, 1, agent.lstm.hidden_size).to(device),
        )  # hidden and cell states (see https://youtu.be/8HyCNIVRbSU)

        start_time = time.time()
        attempted = 0
        while time.time() - start_time < max_time:
            with torch.no_grad():
                action, logprob, _, value, next_lstm_state, param_dict, param_info = agent.get_action_and_value(next_obs, next_lstm_state, next_done, is_training=False)
                action_id = int(action.cpu().item())
                next_obs, reward, done, raw_request, _ = agent.env_step(action_id, param_dict, eval_mode=True)

                if raw_request != '':
                    # 提交到线程池，不阻塞主程序
                    executor.submit(run_fuzzer_in_thread, raw_request)
                    executor.submit(run_c_fuzzer_in_thread, raw_request)

                # Web 集成：输出结构化进度（内部 ≥2s 节流）
                attempted += 1
                api_info = agent.id_obj_map.get(action_id, {})
                write_progress(start_time, max_time, attempted, agent, current={
                    'action_id': action_id,
                    'method': api_info.get('method', ''),
                    'path': api_info.get('path', ''),
                    'status_code': getattr(agent, 'last_status_code', None),
                })

                next_obs = torch.Tensor(next_obs).to(device)
                next_done = torch.tensor(done, dtype=torch.float32).to(device)

                if ab_type == 'lstm':
                    next_lstm_state = (
                        torch.zeros(agent.lstm.num_layers, 1, agent.lstm.hidden_size).to(device),
                        torch.zeros(agent.lstm.num_layers, 1, agent.lstm.hidden_size).to(device),
                    )  # 使lstm遗忘历史状态


        LOGGER.info("Fuzzing complete.")

    else:
        save_dir = './sappo_checkpoints'
        os.makedirs(save_dir, exist_ok=True)
        writer = SummaryWriter(os.path.join(save_dir, "logs"))

        optimizer = optim.Adam(agent.parameters(), lr=1e-4, eps=1e-5)

        # 热启动：train 模式下传了 --model_path 则加载已有 checkpoint 继续训练
        episode = 1
        if model_path:
            warm_ckpt = torch.load(model_path, map_location=device)
            agent.load_state_dict(warm_ckpt["agent_state_dict"])
            if warm_ckpt.get("optimizer_state_dict"):
                optimizer.load_state_dict(warm_ckpt["optimizer_state_dict"])
            episode = int(warm_ckpt.get("episode", 0)) + 1
            LOGGER.info("warm start from {}: resume at episode {}".format(model_path, episode))

        # start
        next_obs = agent.env_reset()
        next_done = torch.tensor(0.0, device=device)
        next_lstm_state = (
            torch.zeros(agent.lstm.num_layers, 1, agent.lstm.hidden_size).to(device),
            torch.zeros(agent.lstm.num_layers, 1, agent.lstm.hidden_size).to(device),
        )  # hidden and cell states (see https://youtu.be/8HyCNIVRbSU)

        start_time = time.time()
        attempted = 0
        # Web 集成：跨 episode 的累计覆盖计数（agent.cover_info 每 episode 被 env_step 清零）
        train_cover_info = [0] * len(h_nodes)
        train_cover_error = [0] * len(h_nodes)
        train_cover_4xx = [0] * len(h_nodes)
        # 最近一次 PPO 更新的指标（供 write_progress 展示；更新前为 None）
        last_pg_loss = None
        last_v_loss = None
        last_entropy = None
        while time.time() - start_time < max_time:
            # ALGO Logic: Storage setup
            obs = torch.zeros((num_steps, obs_dim), device=device)
            actions = torch.zeros((num_steps,), device=device) 
            logprobs = torch.zeros((num_steps,)).to(device)
            rewards = torch.zeros((num_steps,)).to(device)
            dones = torch.zeros((num_steps,)).to(device)
            values = torch.zeros((num_steps)).to(device)

            param_values          = {pname: torch.zeros((num_steps,), device=device) for pname in list(all_param_dict.keys())}
            param_logprobs        = {pname: torch.zeros((num_steps,), device=device) for pname in list(all_param_dict.keys())}
            param_masks           = {pname: torch.zeros((num_steps,), device=device) for pname in list(all_param_dict.keys())}
            param_value_in_params = {pname: [0] * num_steps for pname in list(all_param_dict.keys())}


            initial_lstm_state = (next_lstm_state[0].clone(), next_lstm_state[1].clone())

            # rollout
            rollout_len = 0
            for step in range(0, num_steps):
                LOGGER.info(f"episode={episode}, step={step}")
                obs[step] = next_obs
                dones[step] = next_done

                # ALGO LOGIC: action logic
                with torch.no_grad():
                    action, logprob, _, value, next_lstm_state, param_dict, param_info = agent.get_action_and_value(next_obs, next_lstm_state, next_done)
                    values[step] = value.flatten()
                actions[step] = action
                logprobs[step] = logprob

                for pname in list(param_dict.keys()):
                    if pname in param_info:
                        param_values[pname][step]   = param_info[pname]["value"]
                        param_logprobs[pname][step] = param_info[pname]["logp"]
                        param_value_in_params[pname][step] = param_info[pname]["value_in_param"]
                        param_masks[pname][step] = 1.0
                    else:
                        param_masks[pname][step] = 0.0
                        

                # TRY NOT TO MODIFY: execute the game and log data.
                action_id = int(action.cpu().item())
                next_obs, reward, done, raw_request, info = agent.env_step(action_id, param_dict)

                if raw_request != '':
                    # 提交到线程池，不阻塞主程序
                    executor.submit(run_fuzzer_in_thread, raw_request)
                    executor.submit(run_c_fuzzer_in_thread, raw_request)

                # Web 集成：维护跨 episode 的累计覆盖并输出结构化进度（内部 ≥2s 节流）
                attempted += 1
                sc = getattr(agent, 'last_status_code', None)
                if isinstance(sc, int):
                    if 200 <= sc < 300:
                        train_cover_info[action_id] += 1
                    elif 400 <= sc < 500:
                        train_cover_4xx[action_id] += 1
                    elif sc >= 500:
                        train_cover_error[action_id] += 1
                api_info = agent.id_obj_map.get(action_id, {})
                write_progress(start_time, max_time, attempted, agent, phase='train',
                               current={
                                   'action_id': action_id,
                                   'method': api_info.get('method', ''),
                                   'path': api_info.get('path', ''),
                                   'status_code': sc,
                               },
                               cover_info=train_cover_info, cover_error=train_cover_error,
                               cover_4xx=train_cover_4xx,
                               extra={
                                   'episode': episode,
                                   'policy_loss': last_pg_loss,
                                   'value_loss': last_v_loss,
                                   'entropy': last_entropy,
                                   'episodic_return': agent.episodic_return,
                               })

                rewards[step] = torch.tensor(reward).to(device).view(-1)
                next_obs = torch.Tensor(next_obs).to(device)
                next_done = torch.tensor(done, dtype=torch.float32).to(device)

                if ab_type == 'lstm':
                    next_lstm_state = (
                        torch.zeros(agent.lstm.num_layers, 1, agent.lstm.hidden_size).to(device),
                        torch.zeros(agent.lstm.num_layers, 1, agent.lstm.hidden_size).to(device),
                    )  # 使lstm遗忘历史状态
                
                rollout_len = step + 1

                if info:
                    LOGGER.info(f"episode={episode}, episode_length={info['episode_length']}, episode_return={info['episode_return']}")
                    writer.add_scalar("charts/episodic_return", info['episode_return'], episode)
                    writer.add_scalar("charts/episodic_length", info['episode_length'], episode)
                    break


            # bootstrap value if not done
            with torch.no_grad():
                next_value = agent.get_value(
                    next_obs,
                    next_lstm_state,
                    next_done,
                ).reshape(1, -1)

                rewards = rewards[:rollout_len]
                #rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-8)

                # compute gae
                advantages = torch.zeros_like(rewards).to(device)
                lastgaelam = 0
                for t in reversed(range(rollout_len)):
                    if t == num_steps - 1:
                        nextnonterminal = 1.0 - next_done
                        nextvalues = next_value
                    else:
                        nextnonterminal = 1.0 - dones[t + 1]
                        nextvalues = values[t + 1]
                    delta = rewards[t] + gae_gamma * nextvalues * nextnonterminal - values[t]
                    lastgaelam = delta + gae_gamma * gae_lam * nextnonterminal * lastgaelam
                    advantages[t] = lastgaelam
                returns = advantages + values[:rollout_len]


            # flatten the batch, single env no need
            b_obs = obs[:rollout_len]  # shape: [rollout_len, obs_dim]
            b_logprobs = logprobs[:rollout_len]  # shape: [rollout_len]
            b_actions = actions[:rollout_len]  # shape: [rollout_len]
            b_dones = dones[:rollout_len]  # shape: [rollout_len]
            b_advantages = advantages[:rollout_len]  # shape: [rollout_len]
            b_returns = returns[:rollout_len]  # shape: [rollout_len]
            b_values = values[:rollout_len]  # shape: [rollout_len]

            # prepare param_info_list
            param_info_list = []
            for s in range(rollout_len):
                step_param_info = {}
                for pname in list(all_param_dict.keys()):
                    if param_masks[pname][s] == 0:
                        continue

                    step_param_info[pname] = {
                        "value": param_values[pname][s],
                        "logp": param_logprobs[pname][s],
                        "value_in_param": param_value_in_params[pname][s]
                    }

                param_info_list.append(step_param_info)


            # 添加统计变量
            clipfracs = []
            epoch_v_losses = []
            epoch_pg_losses = []
            epoch_entropy_losses = []
            epoch_old_approx_kls = []
            epoch_approx_kls = []

            if rollout_len <= PPO_MINIBATCH:
                # Optimizing the policy and value network
                for epoch in range(update_epochs):

                    _, newlogprob, entropy, newvalue, _, _, new_out_param_info_list = agent.get_action_and_value(
                        b_obs,
                        initial_lstm_state,
                        b_dones,
                        b_actions.long(),
                        param_info_list
                    )

                    logratio = newlogprob - b_logprobs
                    ratio = logratio.exp()

                    with torch.no_grad():
                        # calculate approx_kl http://joschu.net/blog/kl-approx.html
                        old_approx_kl = (-logratio).mean()
                        approx_kl = ((ratio - 1) - logratio).mean()
                        clipfracs += [((ratio - 1.0).abs() > clip_ratio).float().mean().item()]

                    mb_advantages = b_advantages
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                    # Policy loss
                    pg_loss1 = -mb_advantages * ratio
                    pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - clip_ratio, 1 + clip_ratio)
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                    # Value loss
                    newvalue = newvalue.view(-1)
                    v_loss_unclipped = (newvalue - b_returns) ** 2
                    v_clipped = b_values + torch.clamp(
                        newvalue - b_values,
                        -clip_ratio,
                        clip_ratio,
                    )
                    v_loss_clipped = (v_clipped - b_returns) ** 2
                    v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                    v_loss = 0.5 * v_loss_max.mean()

                    entropy_loss = entropy.mean()
                    loss = pg_loss - 0.01 * entropy_loss + v_loss * 0.5

                    # param actors loss
                    new_param_logprobs = {pname: torch.zeros((num_steps,), device=device) for pname in list(all_param_dict.keys())}
                    for s in range(len(new_out_param_info_list)):
                        step_param_info = new_out_param_info_list[s]
                        for pname, pinfo in step_param_info.items():
                            new_param_logprobs[pname][s] = pinfo["logp"]

                    for pname in list(all_param_dict.keys()):
                        param_logratio = new_param_logprobs[pname][:rollout_len] - param_logprobs[pname][:rollout_len]
                        param_ratio = param_logratio.exp()
                        param_loss1 = -mb_advantages * param_ratio
                        param_loss2 = -mb_advantages * torch.clamp(param_ratio, 1 - clip_ratio, 1 + clip_ratio)
                        param_loss = torch.max(param_loss1, param_loss2).mean()
                        loss += param_loss


                    # 保存每个epoch的损失
                    epoch_v_losses.append(v_loss.item())
                    epoch_pg_losses.append(pg_loss.item())
                    epoch_entropy_losses.append(entropy_loss.item())
                    epoch_old_approx_kls.append(old_approx_kl.item())
                    epoch_approx_kls.append(approx_kl.item())

                    # update 
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                    optimizer.step()

            else:
                # 计算mini-batch数量和需要的数据长度
                # 丢弃不能整除的部分，确保每个mini-batch大小正好为MINI_BATCH_SIZE
                usable_rollout_len = (rollout_len // PPO_MINIBATCH) * PPO_MINIBATCH
                num_minibatches = usable_rollout_len // PPO_MINIBATCH

                # 截取可用数据
                b_obs = b_obs[:usable_rollout_len]
                b_logprobs = b_logprobs[:usable_rollout_len]
                b_actions = b_actions[:usable_rollout_len]
                b_dones = b_dones[:usable_rollout_len]
                b_advantages = b_advantages[:usable_rollout_len]
                b_returns = b_returns[:usable_rollout_len]
                b_values = b_values[:usable_rollout_len]
                param_info_list = param_info_list[:usable_rollout_len]

                for epoch in range(update_epochs):

                    # 添加epoch内的统计
                    epoch_v_loss_sum = 0.0
                    epoch_pg_loss_sum = 0.0
                    epoch_entropy_loss_sum = 0.0
                    epoch_old_approx_kl_sum = 0.0
                    epoch_approx_kl_sum = 0.0
                    epoch_minibatch_count = 0

                    # 创建mini-batch顺序
                    batch_order = np.arange(num_minibatches)
                    np.random.shuffle(batch_order)
                    for batch_idx in batch_order:
                        # 计算当前mini-batch的索引范围
                        start_idx = batch_idx * PPO_MINIBATCH
                        end_idx = start_idx + PPO_MINIBATCH
                        mb_indices = torch.arange(start_idx, end_idx)

                        # 获取正确的LSTM初始状态
                        if start_idx == 0:
                            mb_initial_lstm_state = initial_lstm_state
                        else:
                            with torch.no_grad():
                                obs_prefix = b_obs[:start_idx]
                                dones_prefix = b_dones[:start_idx]
                                _, mb_initial_lstm_state = agent.get_states(
                                    obs_prefix, initial_lstm_state, dones_prefix
                                )

                        # 创建mini-batch数据
                        mb_obs = b_obs[mb_indices]
                        mb_actions = b_actions[mb_indices]
                        mb_logprobs = b_logprobs[mb_indices]
                        mb_dones = b_dones[mb_indices]
                        mb_advantages = b_advantages[mb_indices]
                        mb_returns = b_returns[mb_indices]
                        mb_values = b_values[mb_indices]

                        mb_param_info_list = [param_info_list[i] for i in mb_indices]

                        _, newlogprob, entropy, newvalue, _, _, new_out_param_info_list = agent.get_action_and_value(
                            mb_obs,
                            mb_initial_lstm_state,
                            mb_dones,
                            mb_actions.long(),
                            mb_param_info_list
                        )

                        logratio = newlogprob - mb_logprobs
                        ratio = logratio.exp()

                        with torch.no_grad():
                            # calculate approx_kl http://joschu.net/blog/kl-approx.html
                            old_approx_kl = (-logratio).mean()
                            approx_kl = ((ratio - 1) - logratio).mean()
                            clipfracs += [((ratio - 1.0).abs() > clip_ratio).float().mean().item()]

                        mmb_advantages = mb_advantages
                        mmb_advantages = (mmb_advantages - mmb_advantages.mean()) / (mmb_advantages.std() + 1e-8)

                        # Policy loss
                        pg_loss1 = -mmb_advantages * ratio
                        pg_loss2 = -mmb_advantages * torch.clamp(ratio, 1 - clip_ratio, 1 + clip_ratio)
                        pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                        # Value loss
                        newvalue = newvalue.view(-1)
                        v_loss_unclipped = (newvalue - mb_returns) ** 2
                        v_clipped = mb_values + torch.clamp(
                            newvalue - mb_values,
                            -clip_ratio,
                            clip_ratio,
                        )
                        v_loss_clipped = (v_clipped - mb_returns) ** 2
                        v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                        v_loss = 0.5 * v_loss_max.mean()

                        entropy_loss = entropy.mean()
                        loss = pg_loss - 0.01 * entropy_loss + v_loss * 0.5

                        # 计算 param_actor 损失
                        param_loss_total = 0.0
                        param_count = 0
                        # 按时间步遍历，收集所有参数
                        all_old_logps = []
                        all_new_logps = []
                        all_advantages = []
                        for s in range(PPO_MINIBATCH):
                            new_step_info = new_out_param_info_list[s]
                            old_step_info = mb_param_info_list[s]
                            
                            for pname in new_step_info.keys():  # 只遍历新信息中有的参数
                                if pname in old_step_info:  # 确保旧信息中也有
                                    old_logp = old_step_info[pname]["logp"]
                                    new_logp = new_step_info[pname]["logp"]
                                    # 如果是一维张量，转为标量
                                    if old_logp.dim() > 0:
                                        old_logp = old_logp.squeeze()
                                    if new_logp.dim() > 0:
                                        new_logp = new_logp.squeeze()

                                    all_old_logps.append(old_logp)
                                    all_new_logps.append(new_logp)
                                    all_advantages.append(mmb_advantages[s])
                                    param_count += 1

                        if param_count > 0:
                            # 批量计算
                            old_logps = torch.stack(all_old_logps)
                            new_logps = torch.stack(all_new_logps)
                            advantages = torch.stack(all_advantages)
                            
                            param_logratio = new_logps - old_logps
                            param_ratio = param_logratio.exp()
                            
                            param_loss1 = -advantages * param_ratio
                            param_loss2 = -advantages * torch.clamp(param_ratio, 1 - clip_ratio, 1 + clip_ratio)
                            param_losses = torch.maximum(param_loss1, param_loss2)
                            
                            # 与完整模式保持一致：取平均损失
                            param_loss = param_losses.mean()
                            loss += param_loss

                        # 在计算完损失后，累加统计
                        epoch_v_loss_sum += v_loss.item()
                        epoch_pg_loss_sum += pg_loss.item()
                        epoch_entropy_loss_sum += entropy_loss.item()
                        epoch_old_approx_kl_sum += old_approx_kl.item()
                        epoch_approx_kl_sum += approx_kl.item()
                        epoch_minibatch_count += 1

                        # update 
                        optimizer.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                        optimizer.step()

                    # 计算当前epoch的平均损失
                    if epoch_minibatch_count > 0:
                        epoch_v_losses.append(epoch_v_loss_sum / epoch_minibatch_count)
                        epoch_pg_losses.append(epoch_pg_loss_sum / epoch_minibatch_count)
                        epoch_entropy_losses.append(epoch_entropy_loss_sum / epoch_minibatch_count)
                        epoch_old_approx_kls.append(epoch_old_approx_kl_sum / epoch_minibatch_count)
                        epoch_approx_kls.append(epoch_approx_kl_sum / epoch_minibatch_count)

            # 计算所有epoch的平均损失
            avg_v_loss = np.mean(epoch_v_losses) if epoch_v_losses else 0
            avg_pg_loss = np.mean(epoch_pg_losses) if epoch_pg_losses else 0
            avg_entropy_loss = np.mean(epoch_entropy_losses) if epoch_entropy_losses else 0
            avg_old_approx_kl = np.mean(epoch_old_approx_kls) if epoch_old_approx_kls else 0
            avg_approx_kl = np.mean(epoch_approx_kls) if epoch_approx_kls else 0

            # Web 集成：供下一 episode 的 write_progress 展示
            last_pg_loss = float(avg_pg_loss)
            last_v_loss = float(avg_v_loss)
            last_entropy = float(avg_entropy_loss)

            # 在分mini_batch的情况下，b_returns和b_values已经是截取后的数据
            y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy() 
            var_y = np.var(y_true)
            explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

            # 记录平均损失
            writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], episode)
            writer.add_scalar("losses/value_loss", avg_v_loss, episode)
            LOGGER.info("[episode {}] avg_value_loss: {:.6f}".format(episode, avg_v_loss))
            writer.add_scalar("losses/policy_loss", avg_pg_loss, episode)
            LOGGER.info("[episode {}] avg_pg_loss: {:.6f}".format(episode, avg_pg_loss))
            writer.add_scalar("losses/entropy", avg_entropy_loss, episode)
            writer.add_scalar("losses/old_approx_kl", avg_old_approx_kl, episode)
            writer.add_scalar("losses/approx_kl", avg_approx_kl, episode)
            writer.add_scalar("losses/clipfrac", np.mean(clipfracs) if clipfracs else 0, episode)
            writer.add_scalar("losses/explained_variance", explained_var, episode)
            LOGGER.info("[episode {}] explained_var: {:.6f}".format(episode, explained_var))

            # === 保存模型===
            # 每 episode 覆盖保存 latest（供 Web 端随时取用），另按需保存编号存档
            # 磁盘治理：编号存档（每 20 episode 一个 80MB）默认关闭，仅当 STAR_REST_EPISODE_CKPTS=1 时启用
            torch.save({
                "agent_state_dict": agent.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "episode": episode
            }, os.path.join(save_dir, "sappo_latest.pt"))
            if os.environ.get("STAR_REST_EPISODE_CKPTS") == "1" and episode % 20 == 0:
                ckpt_path = os.path.join(save_dir, f"sappo_ep{episode}.pt")
                torch.save({
                    "agent_state_dict": agent.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "episode": episode
                }, ckpt_path)
                LOGGER.info(f"[episode {episode}] Checkpoint saved at {ckpt_path}")

            episode += 1

        # === 保存最终模型===
        ckpt_path = os.path.join(save_dir, f"sappo_final.pt")
        torch.save({
            "agent_state_dict": agent.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),  
            "episode": episode                       
        }, ckpt_path)
        LOGGER.info(f"sappo_final model saved at {ckpt_path}")

        writer.close()
        LOGGER.info("Training complete.")




