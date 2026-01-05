import pandas as pd
import numpy as np

def generate_synthetic_data(n_samples=1000, anomaly_ratio=0.01):
   
    np.random.seed(42)
    roles = ['Intern', 'Junior', 'Senior', 'Manager', 'Director']
    depts = ['IT', 'HR', 'Sales', 'Finance']
    base_salary_map = {'Intern': 30000, 'Junior': 50000, 'Senior': 80000, 'Manager': 110000, 'Director': 150000}
    
    data = []
    n_anomalies = int(n_samples * anomaly_ratio)
    n_normal = n_samples - n_anomalies

    for _ in range(n_normal):
        role = np.random.choice(roles, p=[0.1, 0.3, 0.3, 0.2, 0.1])
        dept = np.random.choice(depts)
        salary = np.random.normal(base_salary_map[role], 5000)
        overtime = max(0, np.random.normal(10, 5)) 
        data.append([role, dept, salary, overtime, 0])
    for _ in range(n_anomalies):
        anomaly_type = np.random.choice(['salary_manipulation', 'fake_overtime'])
        role = np.random.choice(roles)
        dept = np.random.choice(depts)
        
        if anomaly_type == 'salary_manipulation':
            salary = base_salary_map[role] * 2.5 
            overtime = max(0, np.random.normal(10, 5))
        else:
            salary = np.random.normal(base_salary_map[role], 5000)
            overtime = np.random.normal(120, 10) 
            
        data.append([role, dept, salary, overtime, 1])

    return pd.DataFrame(data, columns=['role', 'department', 'base_salary', 'overtime_hours', 'is_anomaly_label'])