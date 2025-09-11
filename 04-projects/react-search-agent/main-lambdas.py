from dotenv import load_dotenv

load_dotenv()
from langchain import hub
from langchain.agents import AgentExecutor
from langchain.agents.react.agent import create_react_agent
from langchain_core.output_parsers.pydantic import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch

from prompt import REACT_PROMPT_WITH_FORMAT_INSRUCTIONS
from schemas import AgentResponse

tools = [TavilySearch()]
llm = ChatOpenAI(temperature=0, model="gpt-4o", max_retries=3)
react_prompt = hub.pull("hwchase17/react")
# Output parser to ensure the agent's final answer adheres to the AgentResponse schema
output_parser = PydanticOutputParser(pydantic_object=AgentResponse)
react_prompt_with_format_instructions = PromptTemplate(
    input_variables=["tools", "tool_names", "input", "agent_scratchpad"],
    partial_variables={
        "format_instructions": output_parser.get_format_instructions()
    },
    template=REACT_PROMPT_WITH_FORMAT_INSRUCTIONS,
).partial(format_instructions=output_parser.get_format_instructions())


agent = create_react_agent(
    llm=llm, 
    tools=tools, 
    prompt=react_prompt_with_format_instructions)

extract_output = RunnableLambda(
    lambda x: x["output"]
)

parse_output = RunnableLambda(lambda x: output_parser.parse(x))

agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
chain = agent_executor | extract_output | parse_output


def main():
    print("Hello from react-search-agent!")
    # question = "What is the capital of Canada?"
    question = "search for 3 job posting for an ai engineer using langchain in Gurugram on linkdin and list their details"
    result = chain.invoke({"input": question})
    print(f"Question: {question}\nAnswer: {result}")


if __name__ == "__main__":
    main()
