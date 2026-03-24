#!/bin/bash
# merge_cov_recursive.sh
# 用法: ./merge_cov_recursive.sh [BATCH_SIZE] [COVERAGE_DIR] [PART_DIR] [REPORT_DIR] [PHPCOV_PHAR]
# 示例: ./merge_cov_recursive.sh 100 /tmp/coverage /tmp/coverage_part /tmp/report ./phpcov.phar

set -euo pipefail
shopt -s nullglob

BATCH_SIZE=${1:-100}
COVERAGE_DIR=${2:-/tmp/coverage}
PART_DIR=${3:-/tmp/coverage_part}
REPORT_DIR=${4:-/tmp/report}
PHPCOV_PHAR=${5:-./phpcov.phar}
PHP_BIN=${PHP_BIN:-php}   # 可用环境变量覆盖 php 路径

# 调试输出
echo "BATCH_SIZE=$BATCH_SIZE"
echo "COVERAGE_DIR=$COVERAGE_DIR"
echo "PART_DIR=$PART_DIR"
echo "REPORT_DIR=$REPORT_DIR"
echo "PHPCOV_PHAR=$PHPCOV_PHAR"
echo "PHP_BIN=$PHP_BIN"

if ! command -v "$PHP_BIN" >/dev/null 2>&1; then
    echo "Error: php not found at $PHP_BIN" >&2
    exit 1
fi

if [ ! -f "$PHPCOV_PHAR" ]; then
    echo "Error: phpcov phar not found at $PHPCOV_PHAR" >&2
    exit 1
fi

mkdir -p "$PART_DIR"
mkdir -p "$REPORT_DIR"

cov_files=( "$COVERAGE_DIR"/*.cov )
if [ "${#cov_files[@]}" -eq 0 ]; then
    echo "No .cov files found in $COVERAGE_DIR" >&2
    exit 1
fi

echo "Found ${#cov_files[@]} .cov files. Start batching (size $BATCH_SIZE)..."

batch=0
files_in_batch=()

# 分批：把每批文件拷贝到一个临时目录，再把那个目录传给 phpcov
for f in "${cov_files[@]}"; do
    files_in_batch+=("$f")
    if [ "${#files_in_batch[@]}" -ge "$BATCH_SIZE" ]; then
        batch=$((batch+1))
        echo "==> Processing batch $batch ( ${#files_in_batch[@]} files )"
        batch_dir=$(mktemp -d "$PART_DIR/batch_${batch}.XXXX")
        # 复制文件到 batch_dir（保留文件名）
        for ff in "${files_in_batch[@]}"; do
            cp -- "$ff" "$batch_dir/"
        done
        part_cov="$PART_DIR/part_${batch}.cov"
        echo "Running: $PHP_BIN -d memory_limit=-1 \"$PHPCOV_PHAR\" merge --php \"$part_cov\" \"$batch_dir\""
        "$PHP_BIN" -d memory_limit=-1 auto_prepend_file=none "$PHPCOV_PHAR" merge --php "$part_cov" "$batch_dir"
        echo "Generated $part_cov"
        # 删除临时 batch 目录以节省空间
        rm -rf -- "$batch_dir"
        files_in_batch=()
    fi
done

# 处理剩余不足一批的文件
if [ "${#files_in_batch[@]}" -gt 0 ]; then
    batch=$((batch+1))
    echo "==> Processing final batch $batch ( ${#files_in_batch[@]} files )"
    batch_dir=$(mktemp -d "$PART_DIR/batch_${batch}.XXXX")
    for ff in "${files_in_batch[@]}"; do
        cp -- "$ff" "$batch_dir/"
    done
    part_cov="$PART_DIR/part_${batch}.cov"
    echo "Running: $PHP_BIN -d memory_limit=-1 \"$PHPCOV_PHAR\" merge --php \"$part_cov\" \"$batch_dir\""
    "$PHP_BIN" -d memory_limit=-1 auto_prepend_file=none "$PHPCOV_PHAR" merge --php "$part_cov" "$batch_dir"
    echo "Generated $part_cov"
    rm -rf -- "$batch_dir"
    files_in_batch=()
fi

echo "All batches processed. Generated part files under $PART_DIR"

# 递归分层合并 part*.cov，直到剩下 <= 1 个（或很少），以避免最后一步一次性传入大量文件
merge_round=0
merge_batch_size=50   # 每轮合并的子批量大小（可调整）
while true; do
    part_files=( "$PART_DIR"/part_*.cov )
    # 如果只有 0 个或 1 个 part 文件，跳出（0 表示异常）
    count=${#part_files[@]}
    echo "Round $merge_round: found $count part files"
    if [ "$count" -le 1 ]; then
        break
    fi

    merge_round=$((merge_round+1))
    new_parts=()
    i=0
    while [ $i -lt $count ]; do
        j=$((i + merge_batch_size - 1))
        if [ $j -ge $((count-1)) ]; then
            j=$((count-1))
        fi
        # 创建临时目录并拷贝这组 part 文件进来
        tmpdir=$(mktemp -d "$PART_DIR/merge_round${merge_round}_batch.XXXX")
        idx=0
        for ((k=i; k<=j; k++)); do
            cp -- "${part_files[k]}" "$tmpdir/"
            idx=$((idx+1))
        done
        outcov="$PART_DIR/merged_r${merge_round}_b${i}.cov"
        echo " Merging ${idx} files -> $outcov"
        echo "  Command: $PHP_BIN -d memory_limit=-1 \"$PHPCOV_PHAR\" merge --php \"$outcov\" \"$tmpdir\""
        "$PHP_BIN" -d memory_limit=-1 auto_prepend_file=none "$PHPCOV_PHAR" merge --php "$outcov" "$tmpdir"
        echo "  Generated $outcov"
        rm -rf -- "$tmpdir"
        new_parts+=("$outcov")
        i=$((j+1))
    done

    # 删除旧的 part_*.cov（小心：先检查 new_parts 非空）
    echo "Cleaning up old part_*.cov files..."
    for pf in "${part_files[@]}"; do
        rm -f -- "$pf"
    done

    # 将新生成的 merged_r*.cov 重命名为 part_*.cov 以便下一轮继续合并
    for idxp in "${!new_parts[@]}"; do
        mv -- "${new_parts[$idxp]}" "$PART_DIR/part_${idxp}.cov"
    done
done

# 此时 PART_DIR 下应只剩 0 或 1 个 part_*.cov
final_parts=( "$PART_DIR"/part_*.cov )
if [ "${#final_parts[@]}" -eq 0 ]; then
    echo "Error: no merged .cov file found in $PART_DIR" >&2
    exit 1
fi

# 为最终报告创建临时目录，把最终 .cov 放进去，然后用 phpcov merge --html 输入该目录
final_tmpdir=$(mktemp -d "$PART_DIR/final_tmp.XXXX")
for f in "${final_parts[@]}"; do
    cp -- "$f" "$final_tmpdir/"
done

echo "Generating final HTML report into $REPORT_DIR ..."
echo "Final command: $PHP_BIN -d memory_limit=-1 \"$PHPCOV_PHAR\" merge --html \"$REPORT_DIR\" \"$final_tmpdir\""
"$PHP_BIN" -d memory_limit=-1 auto_prepend_file=none "$PHPCOV_PHAR" merge --html "$REPORT_DIR" "$final_tmpdir"

echo "Done. HTML report is in $REPORT_DIR"
# 清理临时目录（可选）
rm -rf -- "$final_tmpdir"

