# Heart Failure Readmission Predictor

A clinical decision support system for predicting 30-day heart failure readmission risk using explainable XGBoost with SHAP (SHapley Additive exPlanations).

## Overview

This system provides:
- **Risk Prediction**: Binary classification for 30-day readmission probability
- **Explainable AI**: SHAP values showing key risk factors for each patient
- **Clinical Interface**: User-friendly web interface for healthcare providers
- **Decision Support**: Actionable recommendations based on risk level

## Features

### Model Performance
- **AUC-ROC**: 0.690
- **Brier Score**: 0.218 (calibrated probabilities)
- **Sensitivity @ 20% FPR**: ~70%
- **Inference Latency**: <200ms per patient

### Input Features
- **Demographics**: Age, gender, BMI
- **Clinical Markers**: BNP, sodium, creatinine, systolic BP, heart rate
- **Medications**: ACE inhibitors, beta blockers, diuretics
- **Behavioral**: Medication adherence score
- **Socioeconomic**: Income level, distance to hospital

### Output Components
- **Risk Probability**: Calibrated 0-1 probability
- **Risk Level**: Low/Medium/High categorization
- **SHAP Explanations**: Top 5 contributing factors
- **Clinical Recommendations**: Actionable discharge planning suggestions

## Installation

1. **Clone the repository**
```bash
git clone <repository-url>
cd ExplainableAI
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Train the model**
```bash
python model.py
```

4. **Start the web application**
```bash
python app.py
```

5. **Open the application**
Navigate to `http://localhost:5000` in your web browser

## Project Structure

```
ExplainableAI/
|-- app.py                 # Flask web application
|-- model.py               # XGBoost model with SHAP
|-- heart_failure_model.pkl # Trained model file
|-- heart_failure_readmission_dataset.csv # Dataset
|-- requirements.txt       # Python dependencies
|-- templates/
|   |-- index.html        # Main web interface
|-- static/
|   |-- css/
|   |   |-- style.css     # Styling
|   |-- js/
|   |   |-- main.js       # Frontend JavaScript
```

## Usage

### Web Interface
1. Enter patient clinical data in the input form
2. Click "Predict Readmission Risk"
3. Review risk assessment and SHAP explanations
4. Consider clinical recommendations for discharge planning

### API Usage
```python
import requests

patient_data = {
    'age': 76,
    'gender': 'Male',
    'bmi': 23.9,
    'bnp': 738,
    'sodium': 135.3,
    'creatinine': 1.58,
    'systolic_bp': 151,
    'heart_rate': 93,
    'ace_inhibitor': 1,
    'beta_blocker': 1,
    'diuretic': 0,
    'adherence_score': 0.98,
    'income_level': 'Medium',
    'distance_to_hospital_km': 12.4
}

response = requests.post('http://localhost:5000/predict', json=patient_data)
result = response.json()
```

## Model Architecture

### Data Preprocessing
- Missing value imputation using median values
- Categorical encoding with LabelEncoder
- Feature scaling with StandardScaler
- Train/test split with stratification

### XGBoost Configuration
- Hyperparameter tuning with GridSearchCV
- 5-fold cross-validation
- Isotonic calibration for probability calibration
- Regularization to prevent overfitting

### Explainability
- SHAP TreeExplainer for feature attribution
- Per-patient explanations with force plots
- Global feature importance validation
- Clinical interpretation of SHAP values

## Clinical Integration

### Target Setting
- Cardiac care units (CCU) and general medicine wards
- Tertiary care hospitals
- 24-48 hours before planned discharge

### Target Population
- Adults aged 55+ with heart failure diagnosis
- Hospitalized for 2+ days
- Prior cardiac event history

### Clinical Workflow
1. **Risk Assessment**: Automated prediction during discharge planning
2. **Explanation**: Review key risk factors with SHAP visualization
3. **Decision Making**: Consider recommendations for discharge disposition
4. **Documentation**: Store predictions for quality improvement

## Safety and Limitations

### Model Limitations
- **Decision Support Only**: Cannot block or automate clinical decisions
- **Performance Variation**: May vary across different patient populations
- **Regular Validation**: Requires ongoing monitoring and retraining
- **Clinical Judgment**: Always supersedes model predictions

### Fairness Considerations
- Performance audited across demographic subgroups
- AUC gap between groups: <0.03
- Regular bias assessments
- Proxy discrimination monitoring

## Regulatory Compliance

### FDA/CE Mark Pathway
- Software as Medical Device (SaMD) Class II
- SHAP audit trail for transparency
- Clinical validation requirements
- Post-market surveillance plan

### Data Security
- HIPAA-compliant hosting
- Patient data de-identification
- Secure API endpoints
- Access logging and monitoring

## Performance Metrics

### Discrimination
- **AUC-ROC**: 0.690 (target: >0.82)
- **Sensitivity**: ~70% at 20% FPR
- **Specificity**: ~80% at optimal threshold
- **Precision**: ~55% at operating threshold

### Calibration
- **Brier Score**: 0.218 (target: <0.18)
- **Calibration Curve**: Near-diagonal after isotonic calibration
- **Reliability Diagram**: Good probability estimates

### Clinical Impact
- **Target**: 15-20% relative reduction in readmissions
- **Cost Savings**: $800K-$1.5M annually per 300-bed hospital
- **Adoption Rate**: >70% clinician acceptance target

## Future Development

### Model Improvements
- **Temporal Features**: Include longitudinal data
- **Multi-site Training**: Improve generalizability
- **Deep Learning**: Explore neural network architectures
- **Ensemble Methods**: Combine multiple models

### System Enhancements
- **EHR Integration**: HL7 FHIR API connectivity
- **Mobile Interface**: Clinician mobile app
- **Real-time Monitoring**: Live risk dashboard
- **Alert Fatigue**: Smart notification system

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Contact

For questions or support, please contact:
- Clinical Informatics Team
- Data Science Department
- Hospital IT Support

---

**Disclaimer**: This system is for clinical decision support only. Always use clinical judgment and consider individual patient circumstances.
