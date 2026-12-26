from pydantic import BaseModel, Field

class Answer(BaseModel):

    answer: str 
    conversation: bool = Field(description="This is an indicator to know if the conversation" \
    "should still continue or no. if the agent has made the decision about the refund this should be False" \
    "if the conversation still need more talk then it's True", default=True)
    
    
class PurchasedItem(BaseModel):
    
    name: str 