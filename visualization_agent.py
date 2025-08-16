import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

class SentimentVisualizationAgent:
    def __init__(self, data_path="restaurant_reviews.csv"):
        # Load the dataset
        self.data = pd.read_csv(data_path)
        # Convert date strings to datetime objects
        self.data['Date'] = pd.to_datetime(self.data['Date'])
        # Map 'Liked' to sentiment labels
        self.data['Sentiment'] = self.data['Liked'].map({1: 'positive', 0: 'negative'})
        
    def generate_plot(self, date_range):
        start_date, end_date = self._parse_date_range(date_range)
        
        # Filter data for the date range
        filtered = self.data[(self.data['Date'] >= start_date) & 
                           (self.data['Date'] <= end_date)]
        
        if filtered.empty:
            return "No data available for the selected date range."
            
        # Group by date and sentiment
        daily_sentiment = filtered.groupby(['Date', 'Sentiment']).size().unstack(fill_value=0)
        
        # Create the plot
        plt.figure(figsize=(10, 6))
        daily_sentiment.plot(kind='line', marker='o')
        plt.title(f"Sentiment Analysis from {start_date.date()} to {end_date.date()}")
        plt.xlabel("Date")
        plt.ylabel("Number of Reviews")
        plt.grid(True)
        plt.tight_layout()
        
        # Save the plot
        filename = f"sentiment_plot_{start_date.date()}_to_{end_date.date()}.png"
        plt.savefig(filename)
        plt.close()
        
        return filename
        
    def _parse_date_range(self, date_range):
        if "last" in date_range.lower():
            days = int(date_range.split()[1])
            end_date = datetime.now()
            start_date = end_date - timedelta(days=days)
        else:
            dates = [d.strip() for d in date_range.split("to")]
            start_date = pd.to_datetime(dates[0])
            end_date = pd.to_datetime(dates[1])
            
        return start_date, end_date

# Example usage
if __name__ == "__main__":
    agent = SentimentVisualizationAgent()
    
    # Test with different date ranges
    plot_file = agent.generate_plot("last 7 days")
    print(f"Plot saved as {plot_file}")
    
    plot_file = agent.generate_plot("2025-07-01 to 2025-07-15")
    print(f"Plot saved as {plot_file}")
