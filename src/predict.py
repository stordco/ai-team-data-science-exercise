#!/usr/bin/env python3
"""CLI tool for delivery time predictions"""

import json
import logging
import sys
import click
import pandas as pd
from common import DeliveryTimePredictor, MODEL_VERSION

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_model():
    """Load the trained model"""
    try:
        model = DeliveryTimePredictor(version=MODEL_VERSION)
        model.load_model()
        logger.info(f"Model {MODEL_VERSION} loaded successfully")
        return model
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        logger.info("Please train a model first with: python -m src.train --save")
        sys.exit(1)


def prepare_features(carrier, service_level, distance_miles, weight, length, width, height, from_state=None, to_state=None):
    """Prepare features for prediction"""
    features = {
        "shipping_distance": distance_miles,
        "package_volume": height * length * width,
        "weight": weight,
        "dimensional_weight": (height * length * width) / 139,
        "weight_ratio": weight / ((height * length * width) / 139 + 0.01),
        "service_level_encoded": {
            "economy": 1,
            "standard": 2,
            "ground": 2,  # Alias for standard
            "three_day": 3,
            "two_day": 4,
            "overnight": 5,
            "express": 5,  # Alias for overnight
        }.get(service_level.lower(), 0),
        "is_weekend": 0,  # Default to weekday
        "is_holiday_season": 0,  # Default to non-holiday
        "day_of_week": 3,  # Default to Wednesday
        "month": 6,  # Default to June
    }

    # Add carrier features
    for c in ["FedEx", "UPS", "USPS", "DHL"]:
        features[f"carrier_name_{c}"] = 1 if carrier.upper() == c.upper() else 0

    # Add state features if provided
    if from_state:
        features[f"from_state_{from_state.upper()}"] = 1
    if to_state:
        features[f"to_state_{to_state.upper()}"] = 1

    return features


def get_warnings(to_state, service_level):
    """Get any known issue warnings"""
    warnings = []
    
    if to_state and to_state.upper() == "NV" and service_level.lower() in ["overnight", "express"]:
        warnings.append("⚠️  Overnight deliveries to Nevada may take longer than expected")
    
    if to_state and to_state.upper() in ["AK", "HI"]:
        warnings.append(f"⚠️  Deliveries to {to_state.upper()} typically take longer")
    
    return warnings


def predict(model, features, to_state=None, service_level=None):
    """Make a prediction using the model"""
    feature_df = pd.DataFrame([features])
    
    # Align with model features
    if model.feature_names:
        for feat in model.feature_names:
            if feat not in feature_df.columns:
                feature_df[feat] = 0
        feature_df = feature_df[model.feature_names]
    
    prediction = model.predict(feature_df)[0]
    
    return {
        "predicted_delivery_days": round(prediction, 1),
        "confidence_interval": {
            "lower_bound": max(0, round(prediction - 1, 1)),
            "upper_bound": round(prediction + 2, 1),
        },
        "warnings": get_warnings(to_state, service_level) if to_state and service_level else []
    }


@click.command()
@click.option('--json-file', type=click.Path(exists=True), help='Path to JSON file with prediction request')
@click.option('--carrier', help='Carrier name (FedEx, UPS, USPS, DHL)')
@click.option('--service-level', help='Service level (economy, standard, overnight, etc.)')
@click.option('--distance', type=float, help='Distance in miles')
@click.option('--weight', type=float, help='Package weight')
@click.option('--length', type=float, help='Package length')
@click.option('--width', type=float, help='Package width')
@click.option('--height', type=float, help='Package height')
@click.option('--from-state', help='Origin state (e.g., CA)')
@click.option('--to-state', help='Destination state (e.g., NY)')
@click.option('--interactive', is_flag=True, help='Interactive mode')
def main(json_file, carrier, service_level, distance, weight, length, width, height, from_state, to_state, interactive):
    """Predict delivery time for a shipment"""
    
    model = load_model()
    
    # Load from JSON file
    if json_file:
        with open(json_file, 'r') as f:
            data = json.load(f)
            carrier = data.get('carrier')
            service_level = data.get('service_level')
            distance = data.get('distance_miles')
            weight = data.get('weight')
            length = data.get('length')
            width = data.get('width')
            height = data.get('height')
            from_state = data.get('from_state')
            to_state = data.get('to_state')
    
    # Interactive mode
    elif interactive or not all([carrier, service_level, distance, weight, length, width, height]):
        print("\n📦 Delivery Time Prediction Tool")
        print("-" * 40)
        
        if not carrier:
            carrier = click.prompt('Carrier (FedEx/UPS/USPS/DHL)', default='FedEx')
        if not service_level:
            service_level = click.prompt('Service level (economy/standard/overnight)', default='standard')
        if not distance:
            distance = click.prompt('Distance in miles', type=float, default=500.0)
        if not weight:
            weight = click.prompt('Package weight', type=float, default=5.0)
        if not length:
            length = click.prompt('Package length', type=float, default=10.0)
        if not width:
            width = click.prompt('Package width', type=float, default=8.0)
        if not height:
            height = click.prompt('Package height', type=float, default=6.0)
        if not from_state:
            from_state = click.prompt('From state (optional)', default='', show_default=False) or None
        if not to_state:
            to_state = click.prompt('To state (optional)', default='', show_default=False) or None
    
    # Prepare features and make prediction
    features = prepare_features(
        carrier, service_level, distance, weight, 
        length, width, height, from_state, to_state
    )
    
    result = predict(model, features, to_state, service_level)
    
    # Display results
    print("\n" + "=" * 40)
    print("📊 PREDICTION RESULTS")
    print("=" * 40)
    print(f"Estimated delivery time: {result['predicted_delivery_days']} days")
    print(f"Confidence interval: {result['confidence_interval']['lower_bound']} - {result['confidence_interval']['upper_bound']} days")
    
    if result['warnings']:
        print("\nWarnings:")
        for warning in result['warnings']:
            print(f"  {warning}")
    
    print("\nInput Summary:")
    print(f"  Carrier: {carrier}")
    print(f"  Service: {service_level}")
    print(f"  Distance: {distance} miles")
    print(f"  Package: {weight}lbs, {length}x{width}x{height}")
    if from_state:
        print(f"  From: {from_state}")
    if to_state:
        print(f"  To: {to_state}")


if __name__ == "__main__":
    main()