from flask import Flask, request, render_template_string
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

app = Flask(__name__)

file_path = r"C:\Users\yoeshwar\OneDrive\Desktop\internships\AIML INTERSHIP\House Price India.csv"
df = pd.read_csv(file_path)

df = df.dropna()

# ✅ FIX: Convert ID to INT (removes .0 problem)
df.index = df.index.astype(int)

for col in df.select_dtypes(include=["object"]).columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])

target = "Price"

X = df.drop(columns=[target])
y = df[target]

features = list(X.columns)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

# =========================
# VISUALIZATION (PYCHARM ONLY)
# =========================

plt.figure()
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Prices")
plt.show()

plt.figure()
plt.barh(features, model.feature_importances_)
plt.title("Feature Importance")
plt.show()

plt.figure()
sns.heatmap(df.corr(), cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# =========================
# CLEAN IDS (NO .0 ISSUE)
# =========================
house_ids = df.index.astype(int).tolist()

html = """
<!DOCTYPE html>
<html>
<head>
<title>House Price System</title>

<style>
body {
    font-family: Arial;
    background: #eef2f7;
    text-align: center;
}

.container {
    width: 60%;
    margin: auto;
    background: white;
    padding: 25px;
    margin-top: 40px;
    border-radius: 12px;
    box-shadow: 0 0 15px rgba(0,0,0,0.1);
}

select, input, button {
    padding: 10px;
    width: 60%;
    margin: 10px;
}

table {
    width: 90%;
    margin: auto;
    border-collapse: collapse;
}

td, th {
    border: 1px solid #ddd;
    padding: 8px;
}

th {
    background: #4CAF50;
    color: white;
}
</style>

</head>

<body>

<div class="container">

<h2>🏠 House Price Prediction System</h2>

<p><b>R2 Score:</b> {{r2}}</p>
<p><b>MAE:</b> {{mae}}</p>

<form method="POST">

<select name="house_id">
<option disabled selected>Select ID</option>
{% for i in house_ids %}
<option value="{{i}}">{{i}}</option>
{% endfor %}
</select>

<br>

<input type="text" name="search_id" placeholder="Enter ID manually">

<br>

<button type="submit">Search</button>

</form>

{% if details %}

<h3>📋 House Details</h3>

<table>
<tr><th>Feature</th><th>Value</th></tr>

{% for k,v in details.items() %}
<tr>
<td>{{k}}</td>
<td>{{v}}</td>
</tr>
{% endfor %}

</table>

<form method="POST">

<input type="hidden" name="house_id" value="{{selected_id}}">

<button type="submit" name="predict" value="yes">Predict Price</button>

</form>

{% endif %}

{% if result %}
<h2>{{result}}</h2>
{% endif %}

</div>

</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def home():
    selected_id = None
    details = None
    result = ""

    if request.method == "POST":

        house_id = request.form.get("house_id")
        search_id = request.form.get("search_id")

        if search_id:
            house_id = search_id

        if house_id is not None and str(house_id).isdigit():
            selected_id = int(house_id)

            if selected_id in df.index:
                row = df.loc[selected_id]

                details = {col: row[col] for col in features}

                if request.form.get("predict"):
                    pred = model.predict([row[features].values])[0]
                    result = f"Predicted Price: ₹ {round(pred,2)}"
            else:
                result = "Invalid ID"

    return render_template_string(html,
                                  house_ids=house_ids,
                                  selected_id=selected_id,
                                  details=details,
                                  result=result,
                                  r2=round(r2,3),
                                  mae=round(mae,2))

if __name__ == "__main__":
    app.run(debug=True)