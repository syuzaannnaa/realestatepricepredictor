import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Step 1: Data Generation
data = {
    'sqft':[1500,2000,2500,1200,1800,3000,2200,1100,3500,2100],
    'bedrooms': [3,3,4,2,3,5,3,2,5,4],
    'bathrooms': [2,2,3,1,2,4,2,1,4,3],
    'age_of_house':[10,5,1,20,15,2,8,30,0,12],
    'price':[300000,410000,520000,210000,340000,650000,440000,180000,750000,420000],
}
df = pd.DataFrame(data)
print("Data successfully created!")

# Step 3: Feature Selection
# Choose our Clues (X) and our Answer (Y)
# X = Feautures ( The Clues)
# Y = Target ( The Answer)
X = df[['sqft','bedrooms','bathrooms','age_of_house']]
y = df['price']

X_train, X_test, y_train,y_test = train_test_split(X, y, test_size=0.2, random_state=42 )

print("Buckets defined successfully!")
print(f"Training clues: {X_train.shape}")
print(f"Testing clues: {X_test.shape}")


# Step 4: Model Training
model = LinearRegression()
model.fit(X_train, y_train)


# Step 5: Evaluation
predictions = model.predict(X_test)
mae = mean_absolute_error(y_test, predictions)
accuracy_score = r2_score(y_test, predictions)

print(f"Average Error: ${mae:,.2f}")
print(f"Accuracy Score (R2): {accuracy_score:.2f}")
print("-" * 25)

# The Interactive Predictor
def get_user_input_predictions():
    print("\n---Enter House Details for Predictions---")
    try:
        sq = float(input("Enter Square Footage:"))
        bd = int(input("Enter Number of Bedrooms:"))
        ba = int(input("Enter Number of Bathrooms:"))
        age = int(input("Enter Age of House (years):"))

        # Format the input for the model
        user_data = np.array([[sq,bd,ba,age]])
        result = model.predict(user_data)

        print(f"\nEstimated Market Value: ${result[0]:,.2f}")
    except ValueError:
        print("Please enter valid numbers!")


# The Final Test
# 1. Create an imaginory House to test the model
# Lt's say: 2100 sqft, 3 bedrooms, 2 bathrooms, 10 years old
my_test_house = [[2100,3,2,10]]

# 2. Ask the model to guess the price
predictions = model.predict(my_test_house)


# 3. Print the result in a nice format
print("---REAL ESTATE TEST---")
print(f"For a house with 2100 sqft, 3 bedrooms, 2 bathrooms, and 10 years old")
print(f"It is predicted that the price is: ${predictions[0]:,.2f}")

# The Budget Filter
st.header("Budget-Friendly Options")
max_budget = st.number_input("Enter your maximum budget ($):", min_value=100000, value=400000)

# Filter the dataframe to show only houses under the budget
affordable_options = df[df['price']<= max_budget]

if not affordable_options.empty:
    st.write(f"We found {len(affordable_options)} houses within your budget:")
    st.dataframe(affordable_options) # Show a clean table of the houses
else:
    st.warning("No houses found in this budget. try increasing your limit!")   