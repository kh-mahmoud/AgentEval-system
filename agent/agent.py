from langgraph.checkpoint.memory import InMemorySaver
from dotenv import load_dotenv
from langchain.agents import create_agent
from models import llm as model
from prompts import agent_system_prompt
from tools import (
    get_user_purchase_history,
    calculate_right_refund,
    issue_refund_ticket,
    get_today_date,
)
from objects import Answer
from uuid import uuid7
from langchain.messages import HumanMessage
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer


load_dotenv()

serde = JsonPlusSerializer(
    allowed_msgpack_modules=[Answer]
)


agent = create_agent(
    model=model,
    system_prompt=agent_system_prompt,
    tools=[
        get_user_purchase_history,
        calculate_right_refund,
        issue_refund_ticket,
        get_today_date,
    ],
    response_format=Answer,
    checkpointer=InMemorySaver(serde=serde),
)


def run_conversation():
    config = {"configurable": {"thread_id": str(uuid7())}}
    text = "I would like to request a refund"
    question = HumanMessage(content=text)
    print(text)

    conversation = True
    while conversation:
        response = agent.invoke({"messages": question}, config=config)
        structured_response = response["structured_response"]
        
        print(structured_response.answer)

        conversation = structured_response.conversation

        if conversation:
            user_input = input("reply: \n")
            question = HumanMessage(content=user_input)

    print("the job is done!")


# run_conversation()