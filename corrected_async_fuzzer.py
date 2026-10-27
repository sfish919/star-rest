# corrected_async_fuzzer.py
import aiohttp
import asyncio
import json
import os
import random
import string
from urllib.parse import urlparse, parse_qs, urlencode, urlunparse

# ---------------- utility mutations ----------------

def random_value_like(v):
    if isinstance(v, bool):
        return not v
    if isinstance(v, int):
        return v + random.randint(1, 100)
    if isinstance(v, float):
        return v + random.random()
    if isinstance(v, str):
        return v + random.choice(string.ascii_letters)
    return v

def random_value_different_type():
    choices = [
        lambda: random.randint(0, 9999),
        lambda: random.random(),
        lambda: ''.join(random.choices(string.ascii_lowercase, k=6)),
        lambda: True,
        lambda: None,
        lambda: [1,2,3],
        lambda: {"a":1}
    ]
    return random.choice(choices)()

def mutate_headers(headers):
    h = dict(headers)
    keys = list(h.keys())
    if keys and random.random() < 0.5:
        k = random.choice(keys)
        h[k] = h[k] + "_X"
    if keys and random.random() < 0.25:
        k = random.choice(keys)
        h.pop(k, None)
    if random.random() < 0.3:
        h["X-Fuzz-Rand"] = ''.join(random.choices(string.ascii_letters, k=6))
    return h

# ---------------- parse raw request ----------------

def parse_raw_http_request(raw: str):
    """
    Parse a raw HTTP request string.
    Returns dict with keys: method, url (full), headers (dict), body (str)
    """
    lines = raw.splitlines()
    if not lines:
        raise ValueError("Empty raw request")

    request_line = lines[0].strip()
    parts = request_line.split()
    if len(parts) < 3:
        raise ValueError("Invalid request line")
    method, path_or_url, version = parts[0], parts[1], parts[2]

    # parse headers
    headers = {}
    i = 1
    while i < len(lines):
        line = lines[i].rstrip("\r")
        i += 1
        if line == "":
            break
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip()] = v.strip()

    # rest is body
    body = "\n".join(lines[i:]).lstrip("\n")

    # build full url: if path_or_url is absolute, use it; otherwise use Host header
    if path_or_url.startswith("http://") or path_or_url.startswith("https://"):
        full_url = path_or_url
    else:
        host = headers.get("Host")
        if not host:
            raise ValueError("Missing Host header and request-line has no absolute URL")
        scheme = "https" if host.endswith(":443") or headers.get("X-Forwarded-Proto","").lower()=="https" else "http"
        # if Host contains port keep it
        full_url = f"{scheme}://{host}{path_or_url}"

    return {
        "method": method,
        "url": full_url,
        "headers": headers,
        "body": body
    }

# ---------------- build mutated request objs ----------------

def make_request_obj(base, method=None, url=None, headers=None, body=None):
    obj = {
        "method": method or base["method"],
        "url": url or base["url"],
        "headers": dict(headers or base["headers"]),
        "body": body if body is not None else base["body"]
    }
    # ensure Content-Length consistent
    body_bytes = obj["body"].encode() if isinstance(obj["body"], str) else (json.dumps(obj["body"]).encode() if isinstance(obj["body"], (dict,list)) else b"")
    obj["headers"]["Content-Length"] = str(len(body_bytes))
    return obj

def make_body_from_params(params, is_json):
    if is_json:
        return json.dumps(params, ensure_ascii=False)
    else:
        # ensure urlencode handles sequences if any
        return urlencode(params, doseq=True)

def mutate_request(base):
    """
    Given parsed base request (with full url), return a list of mutated request objects.
    Each request object: {method, url, headers, body}
    """
    out = []
    base_ct = base["headers"].get("Content-Type", "").lower()
    is_json = "application/json" in base_ct
    is_form = "application/x-www-form-urlencoded" in base_ct

    # parse query from URL
    parsed = urlparse(base["url"])
    query_dict = {k: v[0] for k,v in parse_qs(parsed.query).items()} if parsed.query else {}

    # parse body params for form/json
    json_params = None
    form_params = None
    if is_json and base["body"]:
        try:
            json_params = json.loads(base["body"])
        except:
            json_params = {}
    if is_form and base["body"]:
        form_params = {k: v[0] for k,v in parse_qs(base["body"]).items()}

    # 1) method mutations
    for m in ["GET","POST","PUT","DELETE","PATCH","OPTIONS"]:
        if m != base["method"]:
            out.append(make_request_obj(base, method=m))

    # 2) header mutations
    out.append(make_request_obj(base, headers=mutate_headers(base["headers"])))

    # 3) query param fuzz (逐个)
    if query_dict:
        for k in list(query_dict.keys()):
            # keep type (string) mutate
            q = dict(query_dict)
            q[k] = random_value_like(q[k])
            new_parsed = parsed._replace(query=urlencode(q, doseq=True))
            out.append(make_request_obj(base, url=urlunparse(new_parsed)))

            # change type (random)
            q2 = dict(query_dict)
            q2[k] = random_value_different_type()
            new_parsed = parsed._replace(query=urlencode(q2, doseq=True))
            out.append(make_request_obj(base, url=urlunparse(new_parsed)))

        # add param
        q3 = dict(query_dict)
        q3["fuzz_"+''.join(random.choices(string.ascii_lowercase, k=4))] = "1"
        new_parsed = parsed._replace(query=urlencode(q3, doseq=True))
        out.append(make_request_obj(base, url=urlunparse(new_parsed)))

        # remove param
        q4 = dict(query_dict)
        q4.pop(random.choice(list(q4.keys())), None)
        new_parsed = parsed._replace(query=urlencode(q4, doseq=True))
        out.append(make_request_obj(base, url=urlunparse(new_parsed)))

    # 4) form params fuzz
    if form_params is not None:
        # per-key variations
        for k in list(form_params.keys()):
            p = dict(form_params)
            p[k] = random_value_like(p[k])
            body = make_body_from_params(p, False)
            headers = dict(base["headers"])
            headers["Content-Type"] = "application/x-www-form-urlencoded"
            out.append(make_request_obj(base, headers=headers, body=body))

            p2 = dict(form_params)
            p2[k] = random_value_different_type()
            body2 = make_body_from_params(p2, False)
            headers2 = dict(base["headers"])
            headers2["Content-Type"] = "application/x-www-form-urlencoded"
            out.append(make_request_obj(base, headers=headers2, body=body2))

        # add / remove
        p3 = dict(form_params)
        p3["fuzz_added"] = "1"
        out.append(make_request_obj(base, body=make_body_from_params(p3, False)))
        p4 = dict(form_params)
        if p4:
            p4.pop(random.choice(list(p4.keys())), None)
            out.append(make_request_obj(base, body=make_body_from_params(p4, False)))

    # 5) json params fuzz
    if json_params is not None:
        # if json is object/dict, do per-field
        if isinstance(json_params, dict):
            for k in list(json_params.keys()):
                j = dict(json_params)
                j[k] = random_value_like(j[k])
                body = json.dumps(j, ensure_ascii=False)
                headers = dict(base["headers"])
                headers["Content-Type"] = "application/json"
                out.append(make_request_obj(base, headers=headers, body=body))

                j2 = dict(json_params)
                j2[k] = random_value_different_type()
                body2 = json.dumps(j2, ensure_ascii=False)
                headers2 = dict(base["headers"])
                headers2["Content-Type"] = "application/json"
                out.append(make_request_obj(base, headers=headers2, body=body2))

            # add / remove
            j3 = dict(json_params)
            j3["fuzz_added"] = "x"
            out.append(make_request_obj(base, body=json.dumps(j3, ensure_ascii=False)))
            j4 = dict(json_params)
            if j4:
                j4.pop(random.choice(list(j4.keys())), None)
                out.append(make_request_obj(base, body=json.dumps(j4, ensure_ascii=False)))
        else:
            # if json is list/other, try simple replacement
            out.append(make_request_obj(base, body=json.dumps(random_value_different_type())))
    # ensure uniqueness to avoid duplicate sends
    seen = set()
    uniq = []
    for r in out:
        key = (r["method"], r["url"], r["body"], tuple(sorted(r["headers"].items())))
        if key not in seen:
            seen.add(key)
            uniq.append(r)
    return uniq

# ---------------- async sender ----------------

async def send_single(session, req, timeout=20):
    try:
        async with session.request(req["method"], req["url"], headers=req["headers"], data=req["body"], timeout=timeout) as resp:
            status = resp.status
            # we return the raw-request-like string as in previous requirement
            raw = build_raw_from_req(req)
            if 500 <= status < 600:
                # 5xx 时附带响应体（截断），供 Web 系统记录缺陷证据
                try:
                    body = (await resp.text())[:4096]
                except Exception:
                    body = ""
                return {"status": status, "raw": raw, "response_body": body}
            return status, raw
    except asyncio.TimeoutError:
        return 408, build_raw_from_req(req)
    except Exception:
        # network errors etc treat as 4xx-ish (use 499)
        return 499, build_raw_from_req(req)

def build_raw_from_req(req):
    # Build a simple raw HTTP request string representation
    parsed = urlparse(req["url"])
    path = parsed.path or "/"
    if parsed.query:
        path += "?" + parsed.query
    lines = []
    lines.append(f"{req['method']} {path} HTTP/1.1")
    for k,v in req["headers"].items():
        lines.append(f"{k}: {v}")
    lines.append("")  # blank line
    if req["body"]:
        lines.append(req["body"])
    return "\n".join(lines)

async def async_batch_send(reqs, output_dir, concurrency=50):
    out = {"2xx": [], "4xx": [], "5xx": []}
    os.makedirs(output_dir, exist_ok=True)
    connector = aiohttp.TCPConnector(limit=concurrency)
    timeout = aiohttp.ClientTimeout(total=None)  # we use per-request timeout
    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        tasks = [send_single(session, r) for r in reqs]
        # gather in batches to not explode memory for very large lists
        results = await asyncio.gather(*tasks)
        for item in results:
            if isinstance(item, dict):
                status, raw = item["status"], item["raw"]
            else:
                status, raw = item
            if 200 <= status < 300:
                out["2xx"].append(raw)
            elif 500 <= status < 600:
                out["5xx"].append(item)
                file_name = str_to_md5(raw)
                try:
                    with open('{}/{}'.format(output_dir, file_name), 'w') as f:
                        f.write(raw)
                except:
                    pass
            else:
                out["4xx"].append(raw)
    return out

# ---------------- main entry ----------------

async def c_fuzz_http_request_async(raw_request: str, output_dir, concurrency=50):
    base = parse_raw_http_request(raw_request)
    mutated = mutate_request(base)
    # if mutated empty, at least try base itself
    if not mutated:
        mutated = [make_request_obj(base)]
    # send them asynchronously
    return await async_batch_send(mutated, output_dir=output_dir, concurrency=concurrency)

# ---------------- example usage ----------------

if __name__ == "__main__":
    example_raw = """POST http://httpbin.org/post HTTP/1.1
Host: httpbin.org
Content-Type: application/json
Content-Length: 19

{"user":"a","pass":"b"}"""
    example_raw = """GET /live/1/37728/chat/pullMessage?c=37728&v=01000000037728551204203345091865&u=01000000037728551204203345091865&cId=809393471340218380&timestamp=1765512045543&check=ZWFzeWxpYW8xNzY1NTEyMDU1MjIw&force=1&_t=1765512055221&callback=jsonp_1765512055221_788929004909506 HTTP/1.1
Host: group-live2.easyliao.com
Cookie: jesong_global_static_id=6bd000f3-e3c7-4e8e-a449-0bfbd700f1bb
User-Agent: Mozilla/5.0 (Macintosh; Intel Mac OS X 10.15; rv:145.0) Gecko/20100101 Firefox/145.0
Accept: */*
Accept-Language: zh-CN,zh;q=0.8,zh-TW;q=0.7,zh-HK;q=0.5,en-US;q=0.3,en;q=0.2
Accept-Encoding: gzip, deflate, br
Referer: https://www.eduei.com/
Sec-Fetch-Dest: script
Sec-Fetch-Mode: no-cors
Sec-Fetch-Site: cross-site
Te: trailers
Connection: keep-alive


"""
    res = asyncio.run(c_fuzz_http_request_async(example_raw, concurrency=20))
    print("2xx:", len(res["2xx"]))
    print("4xx:", len(res["4xx"]))
    print("5xx:", len(res["5xx"]))
    # print examples
    if res["2xx"]:
        print("--- example 2xx ---")
        print(res["2xx"][0])
