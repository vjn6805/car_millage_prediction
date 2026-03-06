import json
import joblib
from difflib import get_close_matches

# Vehicle type mileage MINIMUM caps (mileage should not go below these values)
MILEAGE_CAPS = {
    'Petrol': {'Hatchback': 15, 'Sedan': 15, 'SUV': 12},
    'Diesel': {'Hatchback': 15, 'Sedan': 15, 'SUV': 12}
}

def fuzzy_match_car(user_input, car_mapping):
    """Match user input to closest car name"""
    normalized = user_input.lower().replace(' ', '')
    
    # Exact match
    if normalized in car_mapping:
        return car_mapping[normalized]
    
    # Fuzzy match
    matches = get_close_matches(normalized, car_mapping.keys(), n=1, cutoff=0.6)
    if matches:
        return car_mapping[matches[0]]
    
    return None  # Car not found

def apply_mileage_cap(prediction, vehicle_type, fuel_type):
    """Apply MINIMUM mileage cap - mileage should not go below this value"""
    fuel = fuel_type.capitalize()
    if fuel in MILEAGE_CAPS and vehicle_type in MILEAGE_CAPS[fuel]:
        minimum = MILEAGE_CAPS[fuel][vehicle_type]
        return max(prediction, minimum)  # Use max to enforce minimum
    return prediction

def main(context):
    try:
        body = json.loads(context.req.body) if context.req.body else {}
        
        car_name = body.get('car_name')
        fuel_type = body.get('fuel_type')
        year = body.get('year')
        
        if not all([car_name, fuel_type, year]):
            return context.res.json({
                "success": False,
                "error": "Missing required parameters: car_name, fuel_type, year"
            }, 400)
        
        # Load resources
        model = joblib.load('fuel_economy_model.pkl')
        fuel_encoder = joblib.load('fuel_type_encoder.pkl')
        transmission_encoder = joblib.load('transmission_encoder.pkl')
        vtype_encoder = joblib.load('vehicle_type_encoder.pkl')
        
        with open('car_mapping.json', 'r') as f:
            car_mapping = json.load(f)
        
        # Match car name
        car_info = fuzzy_match_car(car_name, car_mapping)
        if not car_info:
            # Fallback: Return default 18 km/l for unknown cars
            return context.res.json({
                "success": True,
                "predicted_mileage": 18.0,
                "car_details": {
                    "matched_name": car_name,
                    "vehicle_type": "Unknown",
                    "year": year,
                    "fuel_type": fuel_type,
                    "transmission": "Unknown",
                    "engine_cc": 0
                },
                "fallback": True,
                "message": "Car not found in database. Returning default mileage of 18 km/l."
            })
        
        vehicle_type = car_info['vehicle_type']
        
        # Default values based on vehicle type
        engine_defaults = {'Hatchback': 1200, 'Sedan': 1500, 'SUV': 2000}
        engine_cc = engine_defaults.get(vehicle_type, 1500)
        
        # Transmission: Manual for hatchback, Automatic for others
        transmission = 'Manual' if vehicle_type == 'Hatchback' else 'Automatic'
        
        # Encode inputs
        fuel_encoded = fuel_encoder.transform([fuel_type])[0]
        transmission_encoded = transmission_encoder.transform([transmission])[0]
        vtype_encoded = vtype_encoder.transform([vehicle_type])[0]
        
        # Predict
        X = [[int(year), fuel_encoded, transmission_encoded, float(engine_cc), vtype_encoded]]
        prediction = model.predict(X)[0]
        
        # Apply mileage cap
        final_mileage = apply_mileage_cap(prediction, vehicle_type, fuel_type)
        
        return context.res.json({
            "success": True,
            "predicted_mileage": round(float(final_mileage), 2),
            "car_details": {
                "matched_name": car_info['original_name'],
                "vehicle_type": vehicle_type,
                "year": year,
                "fuel_type": fuel_type,
                "transmission": transmission,
                "engine_cc": engine_cc
            }
        })
        
    except ValueError as e:
        return context.res.json({"success": False, "error": f"Invalid value: {str(e)}"}, 400)
    except Exception as e:
        return context.res.json({"success": False, "error": str(e)}, 500)
