from langchain.chat_models import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage
import os
from dotenv import load_dotenv
import pandas as pd

load_dotenv()

class FeedbackResponseAgent:
    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)
        
    def analyze_sentiment(self, feedback):
        response = self.llm([
            SystemMessage(content="Analyze the sentiment of this restaurant review as positive, negative, or neutral."),
            HumanMessage(content=feedback)
        ])
        return response.content
        
    def generate_response(self, feedback, sentiment):
        response = self.llm([
            SystemMessage(content=f"""You are a customer service agent for SteamNoodles restaurant. 
            The customer left a {sentiment} review. Generate a polite, professional response that addresses 
            their feedback appropriately. Keep it under 3 sentences."""),
            HumanMessage(content=feedback)
        ])
        return response.content

# Example usage with the dataset
if __name__ == "__main__":
    agent = FeedbackResponseAgent()
    
    # Load sample reviews from the dataset
    df = pd.read_csv("restaurant_reviews.csv")
    sample_reviews = df.sample(5)  # Get 5 random reviews
    
    for index, row in sample_reviews.iterrows():
        review = row['Review']
        actual_sentiment = "positive" if row['Liked'] else "negative"
        
        print(f"\nReview: {review}")
        print(f"Actual Sentiment: {actual_sentiment}")
        
        # Analyze sentiment
        sentiment = agent.analyze_sentiment(review)
        print(f"Predicted Sentiment: {sentiment}")
        
        # Generate response
        response = agent.generate_response(review, sentiment)
        print(f"Response: {response}")
