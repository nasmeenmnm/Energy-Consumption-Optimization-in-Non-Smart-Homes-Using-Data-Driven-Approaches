import os
import re
import joblib
import numpy as np
import pandas as pd
import pulp

# Import the NEW Google GenAI SDK
from google import genai
from dotenv import load_dotenv

class EnergyInferenceEngine:

    def __init__(self):
        print("Initializing Energy Optimization Engine")
        self._load_models()
        self._init_constraints()
        
        # --- INITIALIZE GEMINI ---
        load_dotenv() 
        self.google_api_key = os.environ.get("GOOGLE_API_KEY")

        if self.google_api_key:
            try:
                self.client = genai.Client(api_key=self.google_api_key)
                self.gemini_model_name = "gemini-3.1-flash-lite"
                print(f"Gemini LLM Engine Connected! (Using {self.gemini_model_name})")
            except Exception as e:
                self.client = None
                print(f"Gemini Connection Failed: {e}")
        else:
            self.client = None
            print("CRITICAL: No GOOGLE_API_KEY found in your .env file! AI Recommendations will use standard fallback text.")

    def _load_models(self):
        model_dir = "saved_models"
        self.scaler = joblib.load(os.path.join(model_dir, 'scaler.joblib'))
        self.kmeans = joblib.load(os.path.join(model_dir, 'kmeans.joblib'))
        self.cluster_names = joblib.load(os.path.join(model_dir, 'cluster_names.joblib'))
        self.forecast_model = joblib.load(os.path.join(model_dir, 'forecast_model.joblib'))
        self.baseline_model = joblib.load(os.path.join(model_dir, 'baseline_model.joblib'))

    def _init_constraints(self):
        self.hours = list(range(24))
        self.tariffs = {}
        for h in [23, 0, 1, 2, 3, 4, 5]: self.tariffs[h] = 21.0  
        for h in range(6, 19): self.tariffs[h] = 35.0  
        for h in [19, 20, 21, 22]: self.tariffs[h] = 67.0  
        self.max_kw = 2.5 

        self.shiftable_specs = {
            'washing_machine_count': {'name': 'Washing Machine', 'kw': 1.5, 'duration': 2, 'allowed': [5,6,7,8,16,17,18,22,23]},
            'water_pump_count': {'name': 'Water Pump', 'kw': 1.0, 'duration': 1, 'allowed': [5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23]},
            'iron_count': {'name': 'Iron', 'kw': 1.2, 'duration': 1, 'allowed': [5,6,7,18,19,20,21,22]},
            'rice_cooker_count': {'name': 'Rice Cooker', 'kw': 0.8, 'duration': 1, 'allowed': [5,6,11,12,18,19]}
        }

    
    def _enhance_with_gemini(self, raw_facts, tariff_type):
        if not self.client or not raw_facts:
            print("Skipping Gemini: Using standard fallback insights.")
            return [f"{fact}" for fact in raw_facts]

        insights_text = "\n".join([f"- {i}" for i in raw_facts])

        if tariff_type == 'TOU':
            prompt = f"""
            You are a highly professional Energy Optimization Advisor for a smart-home dashboard in Sri Lanka.
            CONTEXT: The user is on the 'Time of Use' (TOU) tariff. TIME is money. Peak hours (18:30-22:30) cost Rs. 67, while off-peak costs Rs. 21.
            
            SYSTEM FACTS ABOUT TOMORROW:
            {insights_text}
            
            TASK: Rewrite these facts into friendly, punchy bullet points. Focus on the value of shifting tasks away from the evening peak. Keep all exact numbers/rupees. Start each line with an emoji. Do not output conversational filler.
            """
        else:
            prompt = f"""
            You are a highly professional Energy Optimization Advisor for a smart-home dashboard in Sri Lanka.
            CONTEXT: The user is on the 'Standard Block' tariff. VOLUME is money. If their total monthly usage crosses 60, 90, or 120 kWh, their bill will experience massive penalty spikes.
            
            SYSTEM FACTS ABOUT THIS MONTH'S FORECAST:
            {insights_text}
            
            TASK: Rewrite these facts into urgent, helpful, and friendly bullet points. Focus heavily on protecting their monthly tier threshold. Keep all exact kWh numbers and limits. Start each line with an emoji. Do not output conversational filler.
            """

        try:
            response = self.client.models.generate_content(model=self.gemini_model_name, contents=prompt)
            enhanced_insights = [line.strip() for line in response.text.strip().split('\n') if line.strip()]
            if enhanced_insights: 
                print("Gemini successfully generated recommendations.")
                return enhanced_insights
        except Exception as e:
            print(f"Gemini API Call Failed during prediction: {e}")
        return [f"{fact}" for fact in raw_facts]

    
    def process_block_user_request(self, payload):
        current_usage = payload.get('current_month_usage', 0.0)
        days_remaining = payload.get('days_remaining', 15)
        
        
        kw_ratings = {
            "ac": 1.0, "wash": 0.5, "pump": 1.0, "iron": 1.2, 
            "microwave": 1.5, "cooker": 0.8, 
            "fridge": 0.1,
            "fan": 0.07, "light": 0.015, "laptop": 0.06, "charger": 0.01
        }
        daily_habit_kwh = sum(payload['planned_hours'].get(app, 0.0) * kw for app, kw in kw_ratings.items())
        
        # True End-of-Month Forecast
        projected_monthly_usage = round(current_usage + (daily_habit_kwh * days_remaining), 2)
        
        ceb_thresholds = [30, 60, 90, 120, 180]
        status = "SAFE"
        raw_facts = []
        
        for tier in ceb_thresholds:
            if current_usage <= tier < projected_monthly_usage:
                status = "CRITICAL WARNING"
                excess_units = round(projected_monthly_usage - tier, 2)
                raw_facts.append(f"At your current daily rate of {round(daily_habit_kwh, 1)} kWh, your End-of-Month projection is {projected_monthly_usage} kWh. This CROSSES the {tier} kWh tier!")
                if tier == 60: raw_facts.append("Crossing 60 kWh means the fixed charge instantly doubles from Rs. 210 to Rs. 400, and unit rates jump to Rs. 18.50.")
                raw_facts.append(f"To stay safe in the current tier, you must reduce your overall monthly usage by {excess_units} kWh over the next {days_remaining} days.")
                break
                
        if status == "SAFE": raw_facts.append(f"Great job. At your current daily rate, your End-of-Month projection is {projected_monthly_usage} kWh. You are safely below the next tier limit.")

        final_recommendations = self._enhance_with_gemini(raw_facts, tariff_type="Block")
                
        return {
            "tariff_type": "Block",
            "cluster_name": "Block Tariff User",
            "current_usage": float(current_usage),
            "daily_habit_kwh": float(round(daily_habit_kwh, 2)),
            "projected_monthly": float(projected_monthly_usage),
            "savings": 0.0,
            "status": status,
            "recommendations": final_recommendations
        }

    
    def _optimize_schedule(self, user_appliances, planned_times_dict):
        owned = {self.shiftable_specs[k]['name']: self.shiftable_specs[k] 
                 for k, v in user_appliances.items() if k in self.shiftable_specs and v > 0}
        
        if not owned: return 0, 0, {}

        prob = pulp.LpProblem("Optimization", pulp.LpMinimize)
        x = pulp.LpVariable.dicts("run", [(app, h) for app in owned for h in self.hours], cat='Binary')

        prob += pulp.lpSum(x[(app, h)] * owned[app]['kw'] * self.tariffs[h] for app in owned for h in self.hours)

        for app in owned:
            prob += pulp.lpSum(x[(app, h)] for h in self.hours) == owned[app]['duration']
            for h in self.hours:
                if h not in owned[app]['allowed']: prob += x[(app, h)] == 0

        for h in self.hours:
            prob += pulp.lpSum(x[(app, h)] * owned[app]['kw'] for app in owned) <= self.max_kw

        prob.solve(pulp.PULP_CBC_CMD(msg=0))

        schedule = {}
        opt_cost = 0.0
        
        for app in owned:
            hrs = [h for h in self.hours if pulp.value(x[(app, h)]) == 1.0]
            schedule[app] = hrs
            opt_cost += sum(owned[app]['kw'] * self.tariffs[h] for h in hrs)
            
        user_planned_cost = 0.0
        for app in owned:
            blocks = planned_times_dict.get(app, [])
            app_kw = owned[app]['kw']
            if not blocks: user_planned_cost += owned[app]['duration'] * app_kw * 67.0
            else:
                for block in blocks:
                    hour_tariff = self.tariffs.get(block['start_hour'], 67.0)
                    user_planned_cost += app_kw * block['duration'] * hour_tariff

        return opt_cost, user_planned_cost, schedule

    def _generate_recommendations(self, cluster_name, base_kwh, forecast_kwh, schedule, behaviors, savings):
        iron_text = str(behaviors.get('ironing_behavior', '')).lower()
        light_text = str(behaviors.get('turn_off_lights', '')).lower()
        cooling_text = str(behaviors.get('cooling_habit', '')).lower()
        
        raw_facts = []
        if "Evening Peak" in cluster_name: raw_facts.append(f"Tracking as '{cluster_name}'. Must shift heavy appliances away from 18:30-22:30 to avoid Rs. 67 penalty rates.")
        else: raw_facts.append(f"Tracking as '{cluster_name}'. Keep up the off-peak usage habits.")

        if re.search(r'\b(before work|multiple times)\b', iron_text): raw_facts.append("Frequent weekday ironing detected. Batch-ironing on weekends lowers the daily baseline.")
        if re.search(r'\b(forget|comfort)\b', light_text): raw_facts.append("Phantom lighting loads detected. Turning off unused lights saves base load waste.")
        if "all night" in cooling_text: raw_facts.append("AC running all night. Switching to a 2-hour AC timer and using ceiling fans cuts cooling costs significantly.")
        if savings > 0: raw_facts.append(f"The AI Day-Ahead scheduling successfully mathematically shifted tasks to save Rs. {savings:.2f} tomorrow.")

        return self._enhance_with_gemini(raw_facts, tariff_type="TOU")

    def process_request(self, payload):
        hourly = payload['hourly_profile']
        total_load = sum(hourly) if sum(hourly) > 0 else 0.001
        
        pct_night = sum(hourly[0:6]) / total_load
        pct_morning = sum(hourly[6:12]) / total_load
        pct_afternoon = sum(hourly[12:18]) / total_load
        pct_evening = sum(hourly[18:24]) / total_load
        
        scaled_prof = self.scaler.transform([[pct_night, pct_morning, pct_afternoon, pct_evening]])
        cluster_id = self.kmeans.predict(scaled_prof)[0]
        cluster_name = self.cluster_names[cluster_id]

        features = payload['house_features']
        xgb_features = {
            'floor_area': features.get('floor_area', 1500),
            'no_of_household_members': features.get('no_of_household_members', 4),
            'ac_count': features.get('ac_count', 0),
            'fan_count': features.get('fan_count', 0),
            'fridge_count': features.get('fridge_count', 1),
            'tv_count': features.get('tv_count', 1),
            'washing_machine_count': features.get('wash_count', 0), 
            'water_pump_count': features.get('pump_count', 0)       
        }

        base_monthly = self.baseline_model.predict(pd.DataFrame([xgb_features]))[0]
        
        hist = payload['past_week']
        ts_feat = pd.DataFrame([{'lag1': hist[-1], 'lag7': hist[0], 'roll3': np.mean(hist[-3:]), 
                                 'dayofweek': payload['day_of_week'], 'weekend': int(payload['day_of_week'] >= 5)}])
        forecast_daily = self.forecast_model.predict(ts_feat)[0]
        
        planned_times_dict = payload.get('planned_times', {})
        opt_cost, worst_cost, schedule = self._optimize_schedule(payload['appliances'], planned_times_dict)
        savings = worst_cost - opt_cost
        
        recs = self._generate_recommendations(cluster_name, base_monthly, forecast_daily, schedule, payload.get('behaviors', {}), savings)
        
        return {
            "tariff_type": "TOU",
            "cluster_name": cluster_name,
            "monthly_baseline": float(round(base_monthly, 1)),
            "tomorrow_forecast": float(round(forecast_daily, 2)),
            "opt_cost": float(round(opt_cost, 2)),
            "worst_cost": float(round(worst_cost, 2)),
            "savings": float(round(savings, 2)),
            "schedule": schedule,
            "recommendations": recs
        }