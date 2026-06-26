import os
import json
import base64
import datetime
from io import BytesIO
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from flask import Flask, render_template, request, redirect, url_for, flash
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user

from ml_engine import EnergyInferenceEngine

app = Flask(__name__)
app.config['SECRET_KEY'] = 'enterprise_energy_secret'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///energy_database.db'
db = SQLAlchemy(app)

login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

ai_engine = EnergyInferenceEngine()

class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True, nullable=False)
    password = db.Column(db.String(150), nullable=False)
    
    
    floor_area = db.Column(db.Integer, default=1500)
    members = db.Column(db.Integer, default=4)
    ac_count = db.Column(db.Integer, default=0)
    wash_count = db.Column(db.Integer, default=0)
    pump_count = db.Column(db.Integer, default=0)
    iron_count = db.Column(db.Integer, default=0)
    microwave_count = db.Column(db.Integer, default=0)
    cooker_count = db.Column(db.Integer, default=1)
    fridge_count = db.Column(db.Integer, default=1)
    fan_count = db.Column(db.Integer, default=0)
    light_count = db.Column(db.Integer, default=5)
    laptop_count = db.Column(db.Integer, default=0)
    charger_count = db.Column(db.Integer, default=2)
    tv_count = db.Column(db.Integer, default=1)
    
    avg_daily_kwh = db.Column(db.Float, default=4.5) 
    
    
    tariff_type = db.Column(db.String(20), default='Block') 
    current_month_usage = db.Column(db.Float, default=0.0) 
    
    history = db.relationship('PredictionHistory', backref='user', lazy=True)

class PredictionHistory(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.datetime.utcnow)
    inputs_json = db.Column(db.Text, nullable=False)
    results_json = db.Column(db.Text, nullable=False)

@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password') 
        
        if password != confirm_password:
            flash('Passwords do not match. Please try again.', 'danger')
            return redirect(url_for('signup'))
        
        if User.query.filter_by(username=username).first():
            flash('Username already exists.', 'warning')
            return redirect(url_for('signup'))
            
        m1 = float(request.form.get('bill_m1', 0))
        m2 = float(request.form.get('bill_m2', 0))
        m3 = float(request.form.get('bill_m3', 0))
        total_90_days = m1 + m2 + m3
        calculated_daily_kwh = total_90_days / 90.0 if total_90_days > 0 else 4.5
        
        new_user = User(
            username=username,
            password=password, 
            floor_area=int(request.form.get('floor_area', 1500)),
            members=int(request.form.get('members', 4)),
            ac_count=int(request.form.get('ac_count', 0)),
            wash_count=int(request.form.get('wash_count', 0)),
            pump_count=int(request.form.get('pump_count', 0)),
            iron_count=int(request.form.get('iron_count', 0)),
            microwave_count=int(request.form.get('microwave_count', 0)),
            cooker_count=int(request.form.get('cooker_count', 1)),
            fridge_count=int(request.form.get('fridge_count', 1)),
            fan_count=int(request.form.get('fan_count', 0)),
            light_count=int(request.form.get('light_count', 5)),
            laptop_count=int(request.form.get('laptop_count', 0)),
            charger_count=int(request.form.get('charger_count', 2)),
            tv_count=int(request.form.get('tv_count', 1)),
            avg_daily_kwh=calculated_daily_kwh,
            tariff_type=request.form.get('tariff_type', 'Block'), 
            current_month_usage=0.0
        )
        db.session.add(new_user)
        db.session.commit()
        login_user(new_user)
        return redirect(url_for('dashboard'))
        
    return render_template('signup.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        user = User.query.filter_by(username=request.form.get('username'), password=request.form.get('password')).first()
        if user:
            login_user(user)
            return redirect(url_for('dashboard'))
        flash('Invalid credentials.', 'danger')
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))

@app.route('/', methods=['GET'])
@app.route('/dashboard', methods=['GET'])
@login_required
def dashboard():
    return render_template('dashboard.html', user=current_user)

def generate_seaborn_plot(hourly_profile):
    plt.figure(figsize=(8, 4))
    sns.set_theme(style="whitegrid")
    hours = list(range(24))
    sns.lineplot(x=hours, y=hourly_profile, color="#0d6efd", linewidth=3, marker="o")
    plt.fill_between(hours, hourly_profile, color="#0d6efd", alpha=0.2)
    plt.title("Your Inferred Daily Load Curve", fontsize=14, fontweight='bold')
    plt.xlabel("Hour of the Day (0-23)")
    plt.ylabel("Estimated Load Strain")
    plt.xticks(hours)
    plt.tight_layout()
    img = BytesIO()
    plt.savefig(img, format='png')
    img.seek(0)
    plt.close()
    return base64.b64encode(img.getvalue()).decode('utf8')

def parse_time_precision(starts, ends):
    time_blocks = []
    for s, e in zip(starts, ends):
        if not s or not e: continue
        fmt = '%H:%M'
        t_start = datetime.datetime.strptime(s, fmt)
        t_end = datetime.datetime.strptime(e, fmt)
        start_hour = t_start.hour
        diff_minutes = (t_end - t_start).total_seconds() / 60.0
        if diff_minutes < 0: diff_minutes += (24 * 60)
        time_blocks.append({'start_hour': start_hour, 'duration': diff_minutes / 60.0})
    return time_blocks

@app.route('/predict', methods=['POST'])
@login_required
def predict():
    tariff_type = current_user.tariff_type
    tomorrow_date = datetime.datetime.today() + datetime.timedelta(days=1)
    target_date_str = tomorrow_date.strftime('%A, %b %d, %Y')
    
    current_day_of_month = datetime.datetime.today().day
    estimated_current_usage = current_user.avg_daily_kwh * current_day_of_month
    
    
    days_remaining = 30 - current_day_of_month if current_day_of_month < 30 else 1
    
    if tariff_type == 'Block':
        def get_time_as_float(prefix):
            hrs = float(request.form.get(f'{prefix}_hours', 0) or 0.0)
            mins = float(request.form.get(f'{prefix}_mins', 0) or 0.0)
            return hrs + (mins / 60.0)
        payload = {
            "target_date_str": target_date_str,
            "current_month_usage": estimated_current_usage,
            "days_remaining": days_remaining, 
            "house_features": {
                "floor_area": current_user.floor_area, 
                "no_of_household_members": current_user.members,
                "ac_count": current_user.ac_count, 
                "wash_count": current_user.wash_count, 
                "pump_count": current_user.pump_count,
                "iron_count": current_user.iron_count,
                "microwave_count": current_user.microwave_count,
                "cooker_count": current_user.cooker_count,
                "fridge_count": current_user.fridge_count,
                "fan_count": current_user.fan_count,
                "light_count": current_user.light_count,
                "laptop_count": current_user.laptop_count,
                "charger_count": current_user.charger_count,
                "tv_count": current_user.tv_count
            },
            "planned_hours": {
                "ac": get_time_as_float('ac'),
                "wash": get_time_as_float('wash'),
                "pump": get_time_as_float('pump'),
                "iron": get_time_as_float('iron'),
                "microwave": get_time_as_float('microwave'),
                "cooker": get_time_as_float('cooker'),
                "fridge": get_time_as_float('fridge'),
                "fan": get_time_as_float('fan'),
                "light": get_time_as_float('light'),
                "laptop": get_time_as_float('laptop'),
                "charger": get_time_as_float('charger')
        }
        }
        
        ai_results = ai_engine.process_block_user_request(payload)
        
        history_entry = PredictionHistory(user_id=current_user.id, inputs_json=json.dumps(payload), results_json=json.dumps(ai_results))
        db.session.add(history_entry)
        db.session.commit()
        
        return render_template('results_block.html', results=ai_results, target_date_str=target_date_str)
        
    else:
        late_night_act = float(request.form.get('late_night_act', 0.1))
        early_morning_act = float(request.form.get('early_morning_act', 0.8))
        day_act = float(request.form.get('day_act', 0.2))
        evening_act = float(request.form.get('evening_act', 1.0))
        night_act = float(request.form.get('night_act', 0.6))
        
        iron_habit = request.form.get('iron_habit', '')
        light_habit = request.form.get('light_habit', '')
        cooling_habit = request.form.get('cooling_habit', '')
        entertainment_habit = request.form.get('entertainment_habit', '')
        fridge_habit = request.form.get('fridge_habit', '')

        # DYNAMIC TOU MATH: Using explicit UI inventory
        fridge_kw = 0.25 if "frequently" in fridge_habit else 0.15
        
        if "comfort" in light_habit: vampire_lighting = current_user.light_count * 0.015 
        elif "forget" in light_habit: vampire_lighting = current_user.light_count * 0.015 * 0.3 
        else: vampire_lighting = 0.0
            
        charger_phantom = current_user.charger_count * 0.005 

        base_load = (current_user.fridge_count * fridge_kw) + vampire_lighting + charger_phantom
        max_active_load = (
            (current_user.fan_count * 0.07) +         
            (current_user.tv_count * 0.1) +           
            (current_user.laptop_count * 0.06) +      
            (current_user.light_count * 0.015) +      
            ((current_user.floor_area / 100) * 0.02)  
        )
        
        hourly_profile = []
        for h in range(24):
            hour_load = 0.0
            if h >= 23 or h < 5:   hour_load = base_load + (max_active_load * late_night_act)
            elif 5 <= h < 9:       hour_load = base_load + (max_active_load * early_morning_act)
            elif 9 <= h < 17:      hour_load = base_load + (max_active_load * day_act)
            elif 17 <= h < 20:     hour_load = base_load + (max_active_load * evening_act)
            else:                  hour_load = base_load + (max_active_load * night_act)
                
            if "before work" in iron_habit and (6 <= h <= 7): hour_load += (current_user.iron_count * 1.0) 
            elif "multiple times" in iron_habit and (14 <= h <= 18): hour_load += (current_user.iron_count * 0.3) 
                
            if "AC all night" in cooling_habit and (h >= 22 or h <= 5): hour_load += (current_user.ac_count * 1.0) 
            elif "AC with timer" in cooling_habit and (22 <= h <= 2): hour_load += (current_user.ac_count * 1.0)

            if "Heavy TV" in entertainment_habit and (18 <= h <= 23): hour_load += 0.25 
                
            hourly_profile.append(round(hour_load, 3))
                
        avg = current_user.avg_daily_kwh
        past_week = [
            round(avg * 0.90, 2), round(avg * 1.05, 2), round(avg * 0.95, 2), 
            round(avg * 1.10, 2), round(avg * 0.85, 2), round(avg * 1.20, 2), round(avg * 1.10, 2)
        ]
        
        payload = {
            "hourly_profile": hourly_profile,
            "target_date_str": target_date_str,
            "house_features": {
                "floor_area": current_user.floor_area, 
                "no_of_household_members": current_user.members,
                "ac_count": current_user.ac_count, 
                "wash_count": current_user.wash_count, 
                "pump_count": current_user.pump_count,
                "iron_count": current_user.iron_count,
                "microwave_count": current_user.microwave_count,
                "cooker_count": current_user.cooker_count,
                "fridge_count": current_user.fridge_count,
                "fan_count": current_user.fan_count,
                "light_count": current_user.light_count,
                "laptop_count": current_user.laptop_count,
                "charger_count": current_user.charger_count,
                "tv_count": current_user.tv_count
            },
            "appliances": {
                "washing_machine_count": int(request.form.get('run_wash_today', 0)),
                "water_pump_count": int(request.form.get('run_pump_today', 0)),
                "iron_count": int(request.form.get('run_iron_today', 0)),
                "rice_cooker_count": int(request.form.get('run_cooker_today', 0))
            },
            "planned_times": {
                "Washing Machine": parse_time_precision(request.form.getlist('wash_start'), request.form.getlist('wash_end')),
                "Water Pump": parse_time_precision(request.form.getlist('pump_start'), request.form.getlist('pump_end')),
                "Iron": parse_time_precision(request.form.getlist('iron_start'), request.form.getlist('iron_end')),
                "Rice Cooker": parse_time_precision(request.form.getlist('cooker_start'), request.form.getlist('cooker_end'))
            },
            "past_week": past_week,
            "day_of_week": tomorrow_date.weekday(), 
            "behaviors": {
                "ironing_behavior": iron_habit,
                "turn_off_lights": light_habit,
                "cooling_habit": cooling_habit,
                "entertainment_habit": entertainment_habit,
                "fridge_conscious": fridge_habit
            }
        }

        ai_results = ai_engine.process_request(payload)
        graph_url = generate_seaborn_plot(hourly_profile)

        history_entry = PredictionHistory(user_id=current_user.id, inputs_json=json.dumps(payload), results_json=json.dumps(ai_results))
        db.session.add(history_entry)
        db.session.commit()

        return render_template('results.html', 
                               results=ai_results, 
                               graph_url=graph_url, 
                               past_week=past_week, 
                               target_date_str=target_date_str)

@app.route('/history')
@login_required
def history():
    user_history = PredictionHistory.query.filter_by(user_id=current_user.id).order_by(PredictionHistory.timestamp.desc()).all()
    history_data = []
    for item in user_history:
        req = json.loads(item.inputs_json) 
        res = json.loads(item.results_json)
        history_data.append({
            "run_time": item.timestamp.strftime("%b %d, %I:%M %p"), 
            "target_date": req.get("target_date_str", "Unknown Date"), 
            "cluster": res.get("cluster_name", "Block Tariff User"),
            "forecast": res.get("tomorrow_forecast", 0),
            "savings": res.get("savings", 0) 
        })
    return render_template('history.html', history=history_data)

if __name__ == '__main__':
    if not os.path.exists('energy_database.db'):
        with app.app_context():
            db.create_all()
    app.run(debug=True)