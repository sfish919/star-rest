import os
import time
import subprocess
import logging
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
from concurrent.futures import ThreadPoolExecutor, as_completed

# 定义需要监控的目录
WATCH_DIR = '/tmp/xdebug/'

# 设置日志配置
logging.basicConfig(
    filename='/tmp/handle.log',  # 指定日志文件
    level=logging.INFO,  # 设置日志记录级别
    format='%(asctime)s - %(levelname)s - %(message)s'  # 设置日志格式
)


# 处理文件的函数
def process_file(file_path):
    try:
        output_file = '/tmp/coverage/' + file_path.split('_data_')[1] + '.cov'
        # 调用PHP脚本处理文件
        cmd = f'php -d auto_prepend_file=none /var/www/html/save_coverage.php {file_path} {output_file}'
        subprocess.run(cmd, shell=True, check=True)
        logging.info(f"Processed file: {file_path}")
        print(f"Processed file: {file_path}")
        # 处理完成后，可以选择删除或移动文件
        #os.remove(file_path)
    except subprocess.CalledProcessError as e:
        logging.error(f"Error processing file {file_path}: {e}")
        print(f"Error processing file {file_path}: {e}")


# 定义监控类
class FileHandler(FileSystemEventHandler):
    def __init__(self, executor):
        self.executor = executor
        self.futures = []  # 存储正在执行的任务

    def on_created(self, event):
        if not event.is_directory:
            logging.info(f"New file detected: {event.src_path}")
            print(f"New file detected: {event.src_path}")
            # 使用线程池处理新文件
            future = self.executor.submit(process_file, event.src_path)
            self.futures.append(future)

    def check_remaining_tasks(self):
        # 计算仍然未完成的任务
        remaining_tasks = [future for future in self.futures if not future.done()]
        logging.info(f"Remaining tasks in the queue: {len(remaining_tasks)}")
        print(f"Remaining tasks in the queue: {len(remaining_tasks)}")
        return remaining_tasks


if __name__ == "__main__":
    # 使用进程池或线程池来处理文件
    with ThreadPoolExecutor(max_workers=4) as executor:  # 可以调整 max_workers 数量
        event_handler = FileHandler(executor)
        observer = Observer()
        observer.schedule(event_handler, WATCH_DIR, recursive=False)
        observer.start()

        logging.info("Started watching directory: " + WATCH_DIR)
        try:
            while True:
                # 每秒检查一次剩余任务
                event_handler.check_remaining_tasks()
                time.sleep(1)
        except KeyboardInterrupt:
            observer.stop()

        observer.join()
        logging.info("Stopped watching directory: " + WATCH_DIR)

