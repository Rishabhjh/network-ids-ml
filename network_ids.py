"""
Network Intrusion Detection System
Machine Learning-based Malware Analysis (NSL-KDD REAL DATA)
Author: CSAIML060 Team
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import warnings

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix
)

warnings.filterwarnings("ignore")


class NetworkIDS:
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.model = None

    # =====================================================
    # LOAD & PREPROCESS REAL NSL-KDD DATA (FIXED)
    # =====================================================
    def load_nsl_kdd_data(self):
        print("=" * 70)
        print("STEP 1: Loading and Preprocessing REAL NSL-KDD Data")
        print("=" * 70)

        # NSL-KDD has 43 columns (last is difficulty)
        columns = [
            "duration","protocol_type","service","flag","src_bytes","dst_bytes",
            "land","wrong_fragment","urgent","hot","num_failed_logins","logged_in",
            "num_compromised","root_shell","su_attempted","num_root",
            "num_file_creations","num_shells","num_access_files",
            "num_outbound_cmds","is_host_login","is_guest_login",
            "count","srv_count","serror_rate","srv_serror_rate",
            "rerror_rate","srv_rerror_rate","same_srv_rate",
            "diff_srv_rate","srv_diff_host_rate","dst_host_count",
            "dst_host_srv_count","dst_host_same_srv_rate",
            "dst_host_diff_srv_rate","dst_host_same_src_port_rate",
            "dst_host_srv_diff_host_rate","dst_host_serror_rate",
            "dst_host_srv_serror_rate","dst_host_rerror_rate",
            "dst_host_srv_rerror_rate",
            "label",
            "difficulty"
        ]

        train_df = pd.read_csv("data/real/KDDTrain+.txt", names=columns)
        test_df  = pd.read_csv("data/real/KDDTest+.txt", names=columns)

        # -------------------------------
        # Correct Attack Mapping
        # -------------------------------
        def map_attack(label):
            label = str(label).strip().lower().replace(".", "")

            dos = ["neptune", "smurf", "back", "teardrop", "pod", "land"]
            probe = ["satan", "ipsweep", "portsweep", "nmap"]
            r2l = ["guess_passwd", "ftp_write", "imap", "phf",
                   "multihop", "warezmaster", "warezclient"]
            u2r = ["buffer_overflow", "loadmodule", "perl", "rootkit"]

            if label == "normal":
                return "normal"
            elif label in dos:
                return "dos"
            elif label in probe:
                return "probe"
            elif label in r2l:
                return "r2l"
            elif label in u2r:
                return "u2r"
            else:
                return "u2r"

        train_df["attack_type"] = train_df["label"].apply(map_attack)
        test_df["attack_type"] = test_df["label"].apply(map_attack)

        df = pd.concat([train_df, test_df], ignore_index=True)

        print(f"\nDataset shape: {df.shape}")
        print("\nAttack type distribution:")
        print(df["attack_type"].value_counts())

        # Encode categorical features
        cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
        cat_cols.remove("attack_type")

        for col in cat_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))

        # Encode target
        self.label_encoder.fit(df["attack_type"])
        y = self.label_encoder.transform(df["attack_type"])
        X = df.drop(["attack_type", "label", "difficulty"], axis=1)

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        print("\nScaling features...")
        self.X_train = self.scaler.fit_transform(self.X_train)
        self.X_test = self.scaler.transform(self.X_test)

        print("✓ NSL-KDD preprocessing completed successfully!\n")

    # =====================================================
    # TRAIN RANDOM FOREST
    # =====================================================
    def train_random_forest(self):
        print("=" * 70)
        print("STEP 2: Training Random Forest Model")
        print("=" * 70)

        self.model = RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )

        self.model.fit(self.X_train, self.y_train)

        with open("models/random_forest_model.pkl", "wb") as f:
            pickle.dump(self.model, f)

        print("✓ Random Forest trained and saved\n")

    # =====================================================
    # TRAIN SVM (OPTIONAL)
    # =====================================================
    def train_svm(self):
        print("=" * 70)
        print("STEP 2: Training SVM Model")
        print("=" * 70)

        self.model = SVC(kernel="rbf", probability=True)
        self.model.fit(self.X_train[:5000], self.y_train[:5000])

        with open("models/svm_model.pkl", "wb") as f:
            pickle.dump(self.model, f)

        print("✓ SVM trained and saved\n")

    # =====================================================
    # EVALUATION
    # =====================================================
    def evaluate_model(self):
        print("=" * 70)
        print("STEP 3: Model Evaluation")
        print("=" * 70)

        y_pred = self.model.predict(self.X_test)

        acc = accuracy_score(self.y_test, y_pred)
        prec = precision_score(self.y_test, y_pred, average="weighted", zero_division=0)
        rec = recall_score(self.y_test, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(self.y_test, y_pred, average="weighted", zero_division=0)

        print(f"Accuracy  : {acc*100:.2f}%")
        print(f"Precision : {prec*100:.2f}%")
        print(f"Recall    : {rec*100:.2f}%")
        print(f"F1-Score  : {f1*100:.2f}%")

        with open("output/metrics.txt", "w") as f:
            f.write(f"Accuracy: {acc*100:.2f}%\n")
            f.write(f"Precision: {prec*100:.2f}%\n")
            f.write(f"Recall: {rec*100:.2f}%\n")
            f.write(f"F1-Score: {f1*100:.2f}%\n")

        report = classification_report(
            self.y_test, y_pred,
            target_names=self.label_encoder.classes_
        )

        with open("output/classification_report.txt", "w") as f:
            f.write(report)

        self.plot_confusion_matrix(y_pred)

    # =====================================================
    # CONFUSION MATRIX
    # =====================================================
    def plot_confusion_matrix(self, y_pred):
        cm = confusion_matrix(self.y_test, y_pred)

        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=self.label_encoder.classes_,
            yticklabels=self.label_encoder.classes_
        )
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.title("Confusion Matrix - NSL-KDD IDS")
        plt.tight_layout()
        plt.savefig("output/confusion_matrix.png", dpi=300)
        plt.close()

        print("✓ Confusion matrix saved\n")

    # =====================================================
    # REAL-TIME DEMO
    # =====================================================
    def realtime_demo(self, n=15):
        print("=" * 70)
        print("STEP 4: Real-time Detection Demonstration")
        print("=" * 70)

        idx = np.random.choice(len(self.X_test), n, replace=False)
        correct = 0

        for i, idv in enumerate(idx, 1):
            sample = self.X_test[idv:idv+1]
            true = self.label_encoder.inverse_transform([self.y_test[idv]])[0]
            pred = self.label_encoder.inverse_transform(self.model.predict(sample))[0]

            if true == pred:
                correct += 1

            print(f"{i}. True: {true:<7}  Predicted: {pred}")

        print(f"\nReal-time Accuracy: {correct}/{n} ({correct/n*100:.1f}%)\n")


# =====================================================
# MAIN
# =====================================================
def main():
    print("=" * 70)
    print("NETWORK INTRUSION DETECTION SYSTEM")
    print("Machine Learning-based Malware Analysis (NSL-KDD)")
    print("=" * 70)

    ids = NetworkIDS()
    ids.load_nsl_kdd_data()

    print("\nSELECT MODEL TO TRAIN")
    print("1. Random Forest (Recommended)")
    print("2. SVM")

    choice = input("Enter choice (1/2) [default=1]: ").strip() or "1"

    if choice == "2":
        ids.train_svm()
    else:
        ids.train_random_forest()

    ids.evaluate_model()
    ids.realtime_demo()

    print("=" * 70)
    print("PROJECT COMPLETED SUCCESSFULLY!")
    print("Ready for demonstration and presentation 🚀")
    print("=" * 70)


if __name__ == "__main__":
    main()
