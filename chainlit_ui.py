# ==================================================================
# IMPORTS 
# ==================================================================
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.tools import tool
from langgraph.graph import MessagesState, StateGraph, START
from langchain_core.messages import BaseMessage, AIMessage, HumanMessage, AIMessageChunk
from langgraph.prebuilt import ToolNode, tools_condition
import chainlit as cl
import asyncio

# ==================================================================
# LLM 
# ==================================================================
load_dotenv()

groq_key = os.getenv("groq_api_key")
os.environ["GROQ_API_KEY"] = groq_key

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)

# ==================================================================
# LANGGRAPH AGENT 
# ==================================================================
@tool
def multiply(a: int, b: int) -> int:
    """
    Perform multiplication of two integers and return the result.
    """
    return a * b


@tool
def add(a: int, b: int) -> int:
    """
    Perform addition of two integers and return the result.
    """
    return a + b


@tool
def divide(a: int, b: int) -> float:
    """
    Perform division of two integers and return the result.
    """
    return a / b


tools = [add, multiply, divide]
llm_with_tools = llm.bind_tools(tools)

def llm_call(state: MessagesState):
    """LLM decides whether to call a tool or not"""

    response = llm_with_tools.invoke(state["messages"])

    return {"messages": [response]}

tool_node = ToolNode(tools) 

agent_builder = StateGraph(MessagesState)
agent_builder.add_node("llm_call", llm_call)
agent_builder.add_node("tools", tool_node)
agent_builder.add_edge(START, "llm_call")
agent_builder.add_conditional_edges("llm_call", tools_condition)
agent_builder.add_edge("tools", "llm_call")
agent = agent_builder.compile()


# ==================================================================
# CHAINLIT UI
# ==================================================================

def serialize(obj):
    if isinstance(obj, BaseMessage):
        return obj.model_dump()
    raise TypeError(f"{type(obj)} not serializable")

@cl.on_message
async def main(message: cl.Message):

    msg = message.content.strip().lower()

    split_out = msg.split("]")
    user_input = split_out[-1].strip()
    mode = split_out[0].replace("[", "").strip()
    initial_state = {"messages": [HumanMessage(content=user_input)]}

    if mode == "invoke":
        response = agent.invoke(initial_state)
        await cl.Message(content=str(response["messages"][-1].content)).send()

    elif mode == "values":
        i = 1
        async for node_output in agent.astream(initial_state, stream_mode="values"):
            no_msgs = node_output["messages"]
            if isinstance(no_msgs[-1], AIMessage) and no_msgs[-1].content != "":
                await cl.Message(content=f"Final Answer: {no_msgs[-1].content}").send()
            else:
                async with cl.Step(name=f"Step {i}") as step:
                    step.input = no_msgs[0].pretty_repr().replace("================================", "=====")
                    step.output = no_msgs[-1].pretty_repr().replace("================================", "=====")
                i += 1

    elif mode == "updates":
        i = 1
        async for node_output in agent.astream(initial_state, stream_mode="updates"):
            key, value = next(iter(node_output.items()))
            last_msg = value["messages"][-1]
            if isinstance(last_msg, AIMessage) and last_msg.content != "":
                await cl.Message(content=f"Final Answer: {last_msg.content}").send()
            else:
                async with cl.Step(name=f"Step {i}") as step:
                    step.input = key
                    step.output = value["messages"][-1].pretty_repr().replace("================================", "=====")
                i += 1

    elif mode == "messages":
        final_msg = cl.Message(content="")
        await final_msg.send()
        async for chunk, metadata in agent.astream(
            {
                "messages": [HumanMessage(content=user_input)]
            },
            stream_mode="messages"
        ):
            if isinstance(chunk, AIMessageChunk):
                if chunk.content:
                    await asyncio.sleep(1)
                    await final_msg.stream_token(chunk.content)
        await final_msg.update()    

    elif mode == "tasks":
        i = 1
        async for node_output in agent.astream(initial_state, stream_mode="tasks"):
            if "input" in node_output:
                input_data = node_output["input"]
            else:
                output_data = node_output["result"]
                if isinstance(output_data["messages"][-1], AIMessage) and output_data["messages"][-1].content != "":
                    await cl.Message(content=f"Final Answer: {output_data['messages'][-1].content}").send()
                else:
                    async with cl.Step(name=f"Step {i}: {node_output['name']}") as step:
                        step.input = input_data["messages"][0].pretty_repr().replace("================================", "=====")
                        step.output = output_data["messages"][-1].pretty_repr().replace("================================", "=====")
                    i += 1


