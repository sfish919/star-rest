import requests
import os

# 发送HTTP请求的基本信息
url = "https://d29mlr0amy-dsn.algolia.net/1/indexes/*/queries"
headers = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10.15; rv:130.0) Gecko/20100101 Firefox/130.0",
    "Accept": "application/json",
    "Accept-Language": "zh-CN,zh;q=0.8,zh-TW;q=0.7,zh-HK;q=0.5,en-US;q=0.3,en;q=0.2",
    "Content-Type": "text/plain",
    "Origin": "https://apis.guru",
    "Referer": "https://apis.guru/",
    "Sec-Fetch-Dest": "empty",
    "Sec-Fetch-Mode": "cors",
    "Sec-Fetch-Site": "cross-site",
    "Te": "trailers",
    "Connection": "keep-alive"
}

params = {
    "x-algolia-agent": "Algolia%20for%20JavaScript%20(5.35.0)%3B%20Lite%20(5.35.0)%3B%20Browser%3B%20instantsearch.js%20(4.79.2)%3B%20react%20(19.2.0-canary-3fbfb9ba-20250409)%3B%20react-instantsearch%20(7.16.2)%3B%20react-instantsearch-core%20(7.16.2)%3B%20next.js%20(15.3.4)%3B%20JS%20Helper%20(3.26.0)",
    "x-algolia-api-key": "03da9918f8ebfdb40e9b37cfd43ed8c4",
    "x-algolia-application-id": "D29MLR0AMY"
}

# 请求体格式
json_data = {
    "requests": [
        {"indexName": "prod_apis_guru", "highlightPostTag": "__/ais-highlight__", "highlightPreTag": "__ais-highlight__", "page": 1, "query": "t"}
    ]
}

# 创建文件夹以存储下载的文档
#os.makedirs("oas_documents", exist_ok=True)

# 下载OAS文档的函数
def download_oas(swagger_url, name):
    try:
        response = requests.get(swagger_url)
        response.raise_for_status()  # 如果请求失败，将抛出异常
        file_name = name.replace(":", "_") + ".json"  # 替换冒号为下划线并添加扩展名
        file_path = os.path.join("oas_documents", file_name)
        with open(file_path, "wb") as f:
            f.write(response.content)
        print(f"下载成功: {file_name}")
    except requests.exceptions.RequestException as e:
        print(f"下载失败 {name}: {e}")

# 遍历所有页
for page in range(0, 50):  # 页码从0到49
    json_data["requests"][0]["page"] = page
    response = requests.post(url, headers=headers, params=params, json=json_data)
    data = response.json()
    
    # 检查是否有结果
    if "results" in data and len(data["results"]) > 0:
        for hit in data["results"][0]["hits"]:
            name = hit["name"]
            swagger_url = hit.get("swaggerUrl")
            if swagger_url:
                download_oas(swagger_url, name)
    else:
        print(f"第{page}页没有结果")

print("所有文档下载完成！")
