# 基础配置
import os
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()
# 创建 LLM 实例
llm = ChatOpenAI(
    model="glm-5.2",
    api_key=os.environ.get("ZHIPU_API_KEY"), # type: ignore
    base_url="https://open.bigmodel.cn/api/paas/v4/",
    streaming=True,
)

messages = [
    SystemMessage(content="你是金融数据分析助手，回答简洁专业。"),
    HumanMessage(content="用一句话解释什么是ROE"),
]

for chunk in llm.stream(messages):
    print(chunk.content, end="", flush=True)