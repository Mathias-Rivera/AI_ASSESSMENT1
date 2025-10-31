import pandas as pd
import matplotlib.pyplot as plt

# Create a DataFrame with the new results
data = {
    'Metric': ['Accuracy', 'Precision', 'Recall', 'F1 Score'],
    'Score': [0.6359, 0.6288, 0.6636, 0.6457]
}

df = pd.DataFrame(data)

# Create a bar plot
df.plot(
    kind='bar',
    x='Metric',
    y='Score',
    legend=False,
    color='lightgreen',
    figsize=(6, 4)
)

# Add titles and labels
plt.title('Rule-Based AI 2 Performance Metrics')
plt.ylabel('Score')
plt.ylim(0, 1)
plt.grid(axis='y', linestyle='--', alpha=0.7)

# Show metric values on top of bars
for index, value in enumerate(df['Score']):
    plt.text(index, value + 0.02, f"{value:.2f}", ha='center')

plt.show()
