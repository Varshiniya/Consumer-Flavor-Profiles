# Segmenting Consumer Flavor Profiles to Guide New Product Development

## 1. Project Overview

This project focuses on segmenting consumers based on their flavor preferences and food-related characteristics using Machine Learning.

The application uses a Gaussian Mixture Model (GMM) clustering algorithm to identify consumer segments. These segments can help guide food product development, flavor selection, and personalized product recommendations.

A FastAPI backend provides secure APIs for consumer predictions, user management, authentication, prediction history, and administration.

## 2. Project Objectives

- Identify consumer groups based on flavor preferences.
- Apply Machine Learning clustering techniques.
- Support data-driven food product development.
- Provide food and flavor recommendations based on consumer segments.
- Develop a secure and structured backend application.
- Maintain prediction history and user activity records.

## 3. Machine Learning Model

**Algorithm:** Gaussian Mixture Model (GMM)

**Final Model:** GMM with 5 clusters and spherical covariance.

The model uses 19 feature-engineered consumer preference features.

The model and scaler are stored as serialized files and loaded by the backend for prediction.

### Model Files

- `models/final_gmm_k5_model.pkl`
- `models/final_gmm_k5_scaler.pkl`

### Prediction Output

The model identifies a consumer segment from Segment 0 to Segment 4.

The backend also provides segment probabilities and food/product recommendations.

## 4. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Clustering Algorithm | Gaussian Mixture Model |
| Backend Framework | FastAPI |
| API Documentation | Swagger UI |
| Database | SQLite |
| ORM | SQLAlchemy |
| Authentication | JWT |
| Password Security | pwdlib password hashing |
| Development Environment | Visual Studio Code |

## 5. Backend Features

### Authentication
- User registration
- User login
- User logout
- JWT-based authentication
- Secure password hashing

### User Profile
- View profile
- Update profile details
- Change password
- Update theme preference
- View user dashboard

### Consumer Prediction
- Predict consumer flavor segment
- Obtain segment probability information
- Generate food/product recommendations
- Save prediction records

### User History
- View personal prediction history
- View personal activity logs
- View recent prediction records

### Admin Management
- Admin dashboard statistics
- View registered users
- Update user roles
- Activate or deactivate users
- View system activity logs
- View prediction records across users

## 6. API Endpoints

### Authentication

| Method | Endpoint | Description |
|---|---|---|
| POST | `/auth/register` | Register a user |
| POST | `/auth/login` | Login |
| POST | `/auth/logout` | Logout |

### User Profile

| Method | Endpoint | Description |
|---|---|---|
| GET | `/profile/me` | View profile |
| PUT | `/profile/me` | Update profile |
| PUT | `/profile/password` | Change password |
| PUT | `/profile/theme` | Update theme |
| GET | `/profile/dashboard` | View user dashboard |

### Machine Learning

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Application information |
| GET | `/health` | Health check |
| GET | `/features` | View model features |
| GET | `/sample-input` | Get sample prediction input |
| POST | `/predict` | Predict consumer segment |
| GET | `/recommendations` | Get segment recommendations |

### User History

| Method | Endpoint | Description |
|---|---|---|
| GET | `/history/` | View prediction history |
| GET | `/history/activity` | View personal activity logs |

### Admin

| Method | Endpoint | Description |
|---|---|---|
| GET | `/admin/dashboard` | View admin statistics |
| GET | `/admin/users/` | View users |
| PUT | `/admin/users/{user_id}/role` | Update user role |
| PUT | `/admin/users/{user_id}/status` | Update user status |
| GET | `/admin/activity-logs` | View all activity logs |
| GET | `/admin/predictions` | View all prediction records |

## 7. Project Structure

```text
Consumer Flavour Project/
│
├── dataset/
├── models/
│   ├── final_gmm_k5_model.pkl
│   └── final_gmm_k5_scaler.pkl
│
├── outputs/
│
├── routers/
│   ├── auth.py
│   ├── profile.py
│   ├── history.py
│   ├── admin.py
│   └── users.py
│
├── main.py
├── database.py
├── db_models.py
├── schemas.py
├── security.py
├── inspect_model.py
├── README.md
└── requirements.txt
```

## 8. Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/Varshiniya/Consumer-Flavor-Profiles.git
```

### Step 2: Navigate to the Project

```bash
cd Consumer-Flavor-Profiles
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Virtual Environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Start the FastAPI Application

```bash
uvicorn main:app --reload
```

### Step 7: Open Swagger UI

Visit:

http://127.0.0.1:8000/docs

Swagger UI allows users to interact with and test the backend APIs.

## 9. Database

The application uses SQLite with SQLAlchemy ORM.

The database stores:
- User account information
- Password hashes
- User roles and account status
- Prediction history
- User activity logs
- Profile preferences

## 10. Security

- Passwords are stored as secure hashes.
- JWT tokens are used for authentication.
- User endpoints require authentication.
- Admin endpoints require administrator privileges.
- Users can access their own history.
- Admin privileges are checked before administrative operations.

## 11. Future Enhancements

- Professional frontend web application
- Interactive consumer segmentation dashboard
- Visual representation of flavor segments
- Enhanced recommendation interface
- Additional clustering model evaluation
- Improved deployment and production configuration

## 12. Conclusion

The project combines Machine Learning and backend application development to segment consumers according to their flavor preferences.

The GMM clustering model identifies consumer segments, while the FastAPI backend provides secure prediction, recommendation, user management, and administrative functionalities.

The application aims to support data-driven decision-making in new food product development.

---

**Project Title:** Segmenting Consumer Flavor Profiles to Guide New Product Development

**Project Type:** Machine Learning Application with FastAPI Backend
