from dotenv import load_dotenv

load_dotenv()
from langchain import hub
from langchain.agents import AgentExecutor
from langchain.agents.react.agent import create_react_agent
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch

tools = [TavilySearch()]
llm = ChatOpenAI(temperature=0, model="gpt-4o", max_retries=3)
react_prompt = hub.pull("hwchase17/react")
agent = create_react_agent(
    llm=llm, 
    tools=tools, 
    prompt=react_prompt)


agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
chain = agent_executor


def main():
    print("Hello from react-search-agent!")
    question = "What is the capital of Canada?"
    # question = "search for 3 job posting for an ai engineer using langchain in the bay area on linkdin and list their details"
    result = chain.invoke({"input": question})
    print(f"Question: {question}\nAnswer: {result['output']}")


if __name__ == "__main__":
    main()
