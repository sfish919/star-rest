<?php
require_once '/var/www/html/vendor/autoload.php';
use SebastianBergmann\CodeCoverage\RawCodeCoverageData;
// 1. 启动 Xdebug 原生覆盖率收集
    if (extension_loaded('xdebug')) {
        xdebug_set_filter(
            XDEBUG_FILTER_CODE_COVERAGE,
            XDEBUG_PATH_INCLUDE,
            ['/var/www/html']
        );
	xdebug_set_filter(
            XDEBUG_FILTER_CODE_COVERAGE, // 过滤器类型
            XDEBUG_PATH_EXCLUDE,         // 排除路径
            [__DIR__ . '/vendor']        // 需要排除的目录
        );
        xdebug_start_code_coverage(XDEBUG_CC_UNUSED | XDEBUG_CC_DEAD_CODE);
    }

    // 2. 注册 shutdown 函数处理覆盖率数据
    register_shutdown_function(function() {
        // 确保目录存在
        $coverageDir = '/tmp/coverage';
        if (!is_dir($coverageDir)) {
            mkdir($coverageDir, 0777, true);
        }

        // 3. 获取 Xdebug 原始覆盖率数据
        $rawData = xdebug_get_code_coverage();
        xdebug_stop_code_coverage();

	// 添加数据验证
    if (empty($rawData)) {
        return;
    }
	/*
        // 4. 创建临时文件保存原始数据
        $tempDataFile = tempnam(sys_get_temp_dir(), 'xdebug_data_');
	$targetData = RawCodeCoverageData::fromXdebugWithoutPathCoverage($rawData);
        file_put_contents($tempDataFile, serialize($targetData));
	*/
	$targetData = RawCodeCoverageData::fromXdebugWithoutPathCoverage($rawData);
	$file_content = serialize($targetData);
	$hash_name = md5($file_content);
	$tempDataFile = '/tmp/xdebug/xdebug_data_' . $hash_name;
	$tempOutputFile = '/tmp/coverage/' . $hash_name . '.cov';
	if (file_exists($tempOutputFile)) {
	    return;
	}
	file_put_contents($tempOutputFile, '');
	file_put_contents($tempDataFile, $file_content);

        // 5. 创建临时输出文件
        //$tempOutputFile = tempnam($coverageDir, 'tmp_');

	/*
        // 6. 异步处理 - 使用临时文件路径
        $cmd = sprintf(
            'php -d auto_prepend_file=none /var/www/html/save_coverage.php %s %s > /dev/null 2>&1 &',
            escapeshellarg($tempDataFile),
            escapeshellarg($tempOutputFile)
        );

	exec($cmd);
	 */
    });
