from sampletask import AnomalyDetector
from evaluation import generate_synthetic_data
import pandas as pd
import time
import numpy as np

class BatchPipeline:
    def __init__(self):
        self.detector = AnomalyDetector()

    def run_daily_job(self):
        print("Starting Batch Training Pipeline...")
        train_df = generate_synthetic_data(n_samples=2000, anomaly_ratio=0.01) 
        train_df.to_csv("training_data.csv", index=False)
        print("   [INFO] Synthetic training data saved to 'training_data.csv'")
        
        cat_features = ['role', 'department']
        num_features = ['base_salary', 'overtime_hours']
        
        self.detector.train(train_df, cat_features, num_features)
        print("Batch Pipeline Completed Successfully.")

class RealTimePipeline:
    def __init__(self, model_path="model.pkl"):
        self.detector = AnomalyDetector(model_path=model_path)
        self.drift_buffer = []
        try:
            self.detector.load()
        except:
            print("Model not found, please run batch pipeline first.")

    def process_stream(self, record):
      
    
        input_df = pd.DataFrame([record])
        
        start = time.time()
        result = self.detector.predict(input_df)[0]
        latency = (time.time() - start) * 1000
        
        output = {
            "input": record,
            "prediction": result,
            "latency_ms": latency
        }
        

        self.drift_buffer.append(result['anomaly_score'])
        if len(self.drift_buffer) >= 10: 
            if self.detector.check_drift(self.drift_buffer):
                print(f"[SYSTEM] Concept Drift Detected! Triggering retraining workflow...")
            self.drift_buffer = [] 

        return output

def simulate_realtime_stream(n_records=20):
    """Generates synthetic records on the fly to simulate a live stream."""
    roles = ['Intern', 'Junior', 'Senior', 'Manager', 'Director']
    depts = ['IT', 'HR', 'Sales', 'Finance']
    base_salary_map = {'Intern': 30000, 'Junior': 50000, 'Senior': 80000, 'Manager': 110000, 'Director': 150000}
    
    count = 0
    while n_records < 0 or count < n_records:
        role = np.random.choice(roles)
        dept = np.random.choice(depts)
        
   
        if np.random.random() < 0.1:
            salary = base_salary_map[role] * 2.5
            overtime = np.random.normal(10, 5)
        else:
            salary = np.random.normal(base_salary_map[role], 5000)
            overtime = max(0, np.random.normal(10, 5))
            
        yield {'role': role, 'department': dept, 'base_salary': salary, 'overtime_hours': overtime}
        count += 1

if __name__ == "__main__":

    batch_pipeline = BatchPipeline()
    batch_pipeline.run_daily_job()
    

    rt_pipeline = RealTimePipeline()
    
    
    print("\n--- Switching to Live Data Stream (Simulation) ---")
    print("Press Ctrl+C to stop the stream.")
    print(f"{'TIME':<10} | {'STATUS':<10} | {'ROLE':<10} | {'DEPT':<8} | {'SALARY':>12}")
    print("-" * 65)

    try:
        for stream_rec in simulate_realtime_stream(n_records=-1):
            result = rt_pipeline.process_stream(stream_rec)
            
            pred = result['prediction']
            status = "ANOMALY" if pred['is_anomaly'] else "Normal"
            salary_fmt = f"${stream_rec['base_salary']:,.2f}"
            timestamp = time.strftime("%H:%M:%S")
            
            print(f"{timestamp:<10} | {status:<10} | {stream_rec['role']:<10} | {stream_rec['department']:<8} | {salary_fmt:>12}")
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[INFO] Stream stopped by user.")

    print("\nPipeline demonstration finished.")
