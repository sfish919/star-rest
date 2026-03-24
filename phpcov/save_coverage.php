#!/usr/bin/env php
<?php
// 添加内存和时间限制
ini_set('memory_limit', '1024M');
set_time_limit(0);

require 'vendor/autoload.php';

// 接收参数
$dataFile = $argv[1] ?? '';
$outputFile = $argv[2] ?? '';


try {
    // 1. 加载原始 Xdebug 数据
    $raw_content = file_get_contents($dataFile);
 //   $hash = md5($raw_content);
    $rawData = unserialize($raw_content);

    // 2. 创建过滤器
    $filter = new SebastianBergmann\CodeCoverage\Filter;
    $filter->includeDirectory(__DIR__);

    // 排除不需要的目录（性能优化）
    $filter->excludeDirectory(__DIR__ . '/vendor');

    // 3. 创建驱动和覆盖率对象
    $driver = new SebastianBergmann\CodeCoverage\Driver\Xdebug3Driver($filter);
    $coverage = new SebastianBergmann\CodeCoverage\CodeCoverage($driver, $filter);

    $coverage->start("test");

    /*
    $processedData = new SebastianBergmann\CodeCoverage\ProcessedCodeCoverageData;
    $processedData->initializeUnseenData($rawData);

    $lineCoverage = $processedData->lineCoverage();
    $functionCoverage = $processedData->functionCoverage();
    // 开始输出缓冲区
ob_start();

// 进行 var_dump
var_dump($lineCoverage);
var_dump($functionCoverage);

// 获取输出内容
$dumpOutput = ob_get_clean();

// 将输出内容写入日志文件
file_put_contents('/tmp/coverage_debug.log', $dumpOutput . PHP_EOL, FILE_APPEND);

    // 7. 停止覆盖率收集
    $coverage->setData($processedData);
    */
    $coverage->stop();
    $coverage->append($rawData, 'test');

    // 5. 处理并保存为 .cov 格式
    $report = new SebastianBergmann\CodeCoverage\Report\PHP();
    $report->process($coverage, $outputFile);

    // 6. 重命名为最终文件（带 .cov 扩展名）
    //$finalFile = str_replace('tmp_', 'cov_', basename($outputFile)) . '.cov';
  //  $finalFile = $hash . '.cov';
  //  $finalPath = dirname($outputFile) . '/' . $finalFile;
  //  rename($outputFile, $finalPath);


} catch (Throwable $e) {
    file_put_contents('/tmp/coverage_error.log',
        date('Y-m-d H:i:s') . " - " . $e->getMessage() . "\n" . $e->getTraceAsString() . "\n",
        FILE_APPEND
    );
} 

finally {
    // 清理临时数据文件
    if (file_exists($dataFile)) {
        unlink($dataFile);
    }
}
 

