from flask import Flask, render_template, request
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import os

app = Flask(__name__)

# Load model
model = joblib.load("covid_risk_model.joblib")

# Load dataset
df = pd.read_csv("country_wise_latest.csv")


@app.route('/')
def home():
    countries = sorted(df['Country/Region'].unique())
    return render_template("index.html", countries=countries)


@app.route('/predict', methods=['POST'])
def predict():

    selected_country = request.form['country']
    country_data = df[df['Country/Region'] == selected_country]

    confirmed = int(country_data['Confirmed'].values[0])
    deaths = int(country_data['Deaths'].values[0])
    recovered = int(country_data['Recovered'].values[0])
    active = int(country_data['Active'].values[0])

    # NEW DATA
    new_cases = int(country_data['New cases'].values[0])
    weekly_increase = float(country_data['1 week % increase'].values[0])
    who_region = country_data['WHO Region'].values[0]
    confirmed_last_week = int(country_data['Confirmed last week'].values[0])

    # FIXED PREDICTION (Feature name issue solved)
    input_data = pd.DataFrame(
        [[confirmed, deaths, recovered, active]],
        columns=["Confirmed", "Deaths", "Recovered", "Active"]
    )

    prediction = model.predict(input_data)
    risk_level = prediction[0]

    # Risk Message
    if risk_level == "High Risk":
        message = "This country has a high COVID risk. Strict precautions required."
    elif risk_level == "Medium Risk":
        message = "Moderate COVID risk. Maintain safety measures."
    else:
        message = "Low COVID risk. Situation under control."

    # Growth Alert
    if weekly_increase > 20:
        alert = "Rapid Increase ⚠"
    elif weekly_increase > 5:
        alert = "Moderate Growth"
    else:
        alert = "Stable Situation"

    # Extra Metrics
    mortality_rate = round((deaths / confirmed) * 100, 2) if confirmed != 0 else 0
    recovery_rate = round((recovered / confirmed) * 100, 2) if confirmed != 0 else 0

    if not os.path.exists("static"):
        os.makedirs("static")

    # Bar Chart
    plt.figure(figsize=(6,4))
    plt.bar(['Confirmed','Deaths','Recovered','Active'],
            [confirmed, deaths, recovered, active],
            color=['blue','red','green','orange'])
    plt.title(f"COVID Summary - {selected_country}")
    plt.tight_layout()
    plt.savefig("static/chart.png")
    plt.close()

    # Pie Chart
    plt.figure(figsize=(5,5))
    plt.pie([confirmed, deaths, recovered, active],
            labels=['Confirmed','Deaths','Recovered','Active'],
            autopct='%1.1f%%')
    plt.title(f"COVID Distribution - {selected_country}")
    plt.savefig("static/pie_chart.png")
    plt.close()

    # Weekly Comparison Chart
    plt.figure(figsize=(6,4))
    plt.bar(['Last Week','Current Week'],
            [confirmed_last_week, confirmed])
    plt.title(f"Weekly Growth - {selected_country}")
    plt.tight_layout()
    plt.savefig("static/weekly_chart.png")
    plt.close()

    return render_template("index.html",
                           countries=sorted(df['Country/Region'].unique()),
                           country=selected_country,
                           confirmed=confirmed,
                           deaths=deaths,
                           recovered=recovered,
                           active=active,
                           risk=risk_level,
                           mortality=mortality_rate,
                           recovery=recovery_rate,
                           new_cases=new_cases,
                           weekly_increase=weekly_increase,
                           who_region=who_region,
                           risk_message=message,
                           alert=alert)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True, use_reloader=False)