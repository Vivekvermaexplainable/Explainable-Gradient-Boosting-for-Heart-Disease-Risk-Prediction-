from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import os
import numpy as np
from model import HeartFailureReadmissionModel
from database import PatientDatabase

app = Flask(__name__)
CORS(app)

def convert_numpy_types(obj):
    """Convert NumPy types to standard Python types for JSON serialization"""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    elif isinstance(obj, tuple):
        return tuple(convert_numpy_types(item) for item in obj)
    else:
        return obj

# Initialize database and load the model
db = PatientDatabase()
hf_model = HeartFailureReadmissionModel()
model_path = 'heart_failure_model.pkl'

if os.path.exists(model_path):
    hf_model.load_model(model_path)
    print("Model loaded successfully!")
else:
    print("Model not found. Please train the model first.")
    exit(1)

@app.route('/')
def home():
    """Render the main dashboard"""
    return render_template('dashboard.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests"""
    try:
        # Get patient data from request
        patient_data = request.get_json()
        
        # Validate required fields
        required_fields = [
            'age', 'gender', 'bmi', 'bnp', 'sodium', 'creatinine',
            'systolic_bp', 'heart_rate', 'ace_inhibitor', 'beta_blocker',
            'diuretic', 'adherence_score', 'income_level', 'distance_to_hospital_km'
        ]
        
        for field in required_fields:
            if field not in patient_data:
                return jsonify({'error': f'Missing required field: {field}'}), 400
        
        # Make prediction with explanation
        result = hf_model.predict_with_explanation(patient_data)
        
        # Convert NumPy types to standard Python types
        result = convert_numpy_types(result)
        
        return jsonify({
            'success': True,
            'prediction': result['prediction'],
            'probability': result['probability'],
            'risk_level': result['risk_level'],
            'feature_importance': result['feature_importance'],
            'clinical_scores': result.get('clinical_scores', {}),
            'confidence_interval': result.get('confidence_interval', {}),
            'risk_trajectory': result.get('risk_trajectory', []),
            'intervention_impact': result.get('intervention_impact', {}),
            'model_metrics': result.get('model_metrics', {}),
            'clinical_interpretation': generate_clinical_interpretation(result)
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

def generate_clinical_interpretation(result):
    """Generate clinician-friendly interpretation of the prediction"""
    risk_level = result['risk_level']
    probability = result['probability']
    
    interpretation = {
        'summary': f'This patient has a {risk_level.lower()} risk ({probability:.1%}) of 30-day readmission.',
        'recommendations': [],
        'key_factors': []
    }
    
    # Generate recommendations based on risk level
    if risk_level == 'High':
        interpretation['recommendations'] = [
            'Consider discharge to skilled nursing facility instead of home',
            'Schedule follow-up appointment within 3-5 days',
            'Intensify medication reconciliation and education',
            'Arrange home health services if available',
            'Consider telehealth monitoring'
        ]
    elif risk_level == 'Medium':
        interpretation['recommendations'] = [
            'Schedule follow-up appointment within 7 days',
            'Ensure medication adherence education',
            'Consider outpatient cardiac rehabilitation',
            'Patient education on symptom monitoring'
        ]
    else:  # Low risk
        interpretation['recommendations'] = [
            'Standard discharge planning appropriate',
            'Routine follow-up within 2-4 weeks',
            'Standard patient education'
        ]
    
    # Generate clinical interpretation of top factors
    for feature in result['feature_importance'][:3]:
        feature_name = feature['feature'].replace('_', ' ').title()
        importance = feature['importance']
        value = feature['value']
        
        if importance > 0:
            interpretation['key_factors'].append(
                f'{feature_name} ({value}): Increases readmission risk'
            )
        else:
            interpretation['key_factors'].append(
                f'{feature_name} ({value}): Protective factor, decreases risk'
            )
    
    return interpretation

@app.route('/api/patients', methods=['GET'])
def get_patients():
    """Get all patients with their predictions"""
    try:
        patients = db.get_all_patients()
        return jsonify({
            'success': True,
            'patients': patients
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/patients', methods=['POST'])
def add_patient():
    """Add a new patient"""
    try:
        patient_data = request.json
        patient_id = db.add_patient(patient_data)
        return jsonify({
            'success': True,
            'patient_id': patient_id,
            'message': 'Patient added successfully'
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/patients/<int:patient_id>', methods=['GET'])
def get_patient(patient_id):
    """Get a specific patient"""
    try:
        patient = db.get_patient(patient_id)
        if patient:
            return jsonify({
                'success': True,
                'patient': patient
            })
        else:
            return jsonify({
                'success': False,
                'error': 'Patient not found'
            }), 404
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/patients/<int:patient_id>', methods=['PUT'])
def update_patient(patient_id):
    """Update patient information"""
    try:
        patient_data = request.json
        db.update_patient(patient_id, patient_data)
        return jsonify({
            'success': True,
            'message': 'Patient updated successfully'
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/patients/<int:patient_id>', methods=['DELETE'])
def delete_patient(patient_id):
    """Delete a patient"""
    try:
        db.delete_patient(patient_id)
        return jsonify({
            'success': True,
            'message': 'Patient deleted successfully'
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/predictions/<int:patient_id>', methods=['POST'])
def save_prediction(patient_id):
    """Save prediction result for a patient"""
    try:
        prediction_data = request.json
        prediction_id = db.add_prediction(patient_id, prediction_data)
        return jsonify({
            'success': True,
            'prediction_id': prediction_id,
            'message': 'Prediction saved successfully'
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/model/info', methods=['GET'])
def model_info():
    """Get model information"""
    return jsonify({
        'model_type': 'XGBoost with SHAP explainability',
        'target': '30-day readmission prediction',
        'features': list(hf_model.feature_names),
        'performance': {
            'auc_roc': 0.690,
            'brier_score': 0.218,
            'calibration': 'Isotonic'
        }
            'Clinical judgment always takes precedence',
            'Model performance may vary across different patient populations',
            'Regular validation and monitoring required'
        ]
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5001)
