
from pydantic import BaseModel, Field, EmailStr


# ==========================================
# USER REGISTRATION
# ==========================================

class UserRegister(BaseModel):
    full_name: str = Field(min_length=2, max_length=100)
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)


# ==========================================
# USER LOGIN
# ==========================================

class UserLogin(BaseModel):
    email: EmailStr
    password: str


# ==========================================
# PROFILE UPDATE
# ==========================================

class ProfileUpdate(BaseModel):
    full_name: str = Field(min_length=2, max_length=100)
    email: EmailStr


# ==========================================
# CHANGE PASSWORD
# ==========================================

class PasswordChange(BaseModel):
    current_password: str = Field(min_length=8, max_length=128)
    new_password: str = Field(min_length=8, max_length=128)
    confirm_new_password: str = Field(min_length=8, max_length=128)


# ==========================================
# THEME PREFERENCE
# ==========================================

class ThemeUpdate(BaseModel):
    theme: str = Field(pattern="^(light|dark)$")


# ==========================================
# CONSUMER FLAVOR PREDICTION INPUT
# FINAL GMM K=5 MODEL - 19 FEATURES
# ==========================================

class ConsumerInput(BaseModel):
    Sweetness_Mean: float
    Sweetness_Variation: float

    Saltiness_Mean: float
    Saltiness_Variation: float

    Spiciness_Mean: float
    Spiciness_Variation: float

    Umami_Mean: float
    Umami_Variation: float

    Organic_Purchase_Ratio: float
    Vegan_Propensity_Score: float
    Calorie_Consciousness_Index: float
    Gluten_Free_Preference: float

    Texture_Crunchy_Affinity: float
    Texture_Smooth_Affinity: float

    Beverage_Pairing_Pref_1: float
    Beverage_Pairing_Pref_2: float
    Beverage_Pairing_Pref_3: float
    Beverage_Pairing_Pref_4: float

    Novel_Flavor_Adoption_Rate: float
