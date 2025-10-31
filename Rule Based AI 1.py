import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Load the dataset
df = pd.read_csv('CyberBullying Dataset.csv')

# Rule-based AI 1
def check_bullying(text):
    # Expanded keywords and ensured case-insensitivity by moving .lower() application
    CyberBullyingKeywords = [
        "weirdo", "dumbass", "pathetic", 
        "loser" , "worthless", "annoying", "ugly", 
        "fat", "stupid", "idiot"
        ]
    
    # Ensure text is treated as a string and converted to lowercase for matching
    text_lower = str(text).lower() 
    
    for keyword in CyberBullyingKeywords:
        if keyword in text_lower:
            return 1  # Predicts Cyberbullying
    
    return 0  # Predicts Not Cyberbullying

# Predict using rule-based AI, using the correct column name 'Text'
df['ai_1_pred'] = df['Text'].apply(check_bullying)

# Evaluation for CyberBullyingKeywords, using the correct label column 'CB_Label'
accuracy_1 = accuracy_score(df['CB_Label'], df['ai_1_pred'])
precision_1 = precision_score(df['CB_Label'], df['ai_1_pred'])
recall_1 = recall_score(df['CB_Label'], df['ai_1_pred'])
f1_1 = f1_score(df['CB_Label'], df['ai_1_pred'])

print('check_bullying Evaluation:')
print(f'Accuracy: {accuracy_1:.4f}')
print(f'Precision: {precision_1:.4f}')
print(f'Recall: {recall_1:.4f}')
print(f'F1 Score: {f1_1:.4f}\n')