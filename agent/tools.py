from langchain.tools import tool
from dotenv import load_dotenv
from data import users_data
from typing import List
from objects import PurchasedItem
from datetime import date


load_dotenv()


@tool
def get_user_purchase_history(user: str) :
    """ this tool take user as input and return the purchase history of this user if exists otherwise return None"""
    
    print(user)
    if(users_data.get(user)):
        return users_data[user]
    return {"status":"there was no user found"}

@tool
def calculate_right_refund(user: str,items: List[PurchasedItem]) :
    """ this tool take user as input and the items that the user want to return and return the right amount of refund if eligible"""
    print(user)
    if(users_data.get(user)):
        
        total_refund = 0
        
        for item in items:
            if(users_data[user].get(item.name)):
                total_refund += users_data[user][item.name]["price"]
        return f"the value of the refund is {total_refund}"         
    return {"status":"there was no user found"}


@tool
def issue_refund_ticket(user:str, refund_amount: int) -> str:
    """this tool will send a ticket to the right team to return the refund"""

    return f"a refund ticket has been issued successfully with the amount of {refund_amount}"

@tool
def get_today_date() -> str:
    """Return today's date in YYYY-MM-DD format
    This tool takes no arguments
    only use if a user exist and an item is present for refund"""
    return date.today().isoformat()

