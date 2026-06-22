# 验证安装
# import zai
# print(zai.__version__) 验证安装
# ————————基础调用——————————
'''
import os
from zai import ZhipuAiClient
api_key = os.environ.get('ZHIPU_API_KEY')
client = ZhipuAiClient(api_key = api_key)  

response = client.chat.completions.create(
    model="glm-5.2",
    messages=[
        {"role": "user", "content": "你好，介绍一下你自己"},
    ],
    thinking={
        "type": "enabled"    # 启用深度思考模式
    },
    reasoning_effort="max",  # 推理程度
    max_tokens=65536,          # 最大输出 tokens
    temperature=1.0           # 控制输出的随机性
)

# 获取完整回复
print(response.choices[0].message) # type: ignore
'''

# ___________流式调用————————————————
import os
from zai import ZhipuAiClient


api_key = os.environ.get('ZHIPU_API_KEY')  
client = ZhipuAiClient(api_key=api_key)
response = client.chat.completions.create(
    model="glm-5.2",
    messages=[
        {"role": "user", "content": "你好，介绍一下你自己"}
    ],
    thinking={
        "type": "enabled"    # 启用深度思考模式
    },
    reasoning_effort="max",  # 推理程度 
    stream=True,              # 启用流式输出
    max_tokens=65536,          # 最大输出tokens
    temperature=1.0           # 控制输出的随机性
)

# 流式获取回复
for chunk in response:
    if chunk.choices[0].delta.reasoning_content: # type: ignore
        print(chunk.choices[0].delta.reasoning_content, end='', flush=True) # type: ignore

    if chunk.choices[0].delta.content:# type: ignore
        print(chunk.choices[0].delta.content, end='', flush=True)# type: ignore