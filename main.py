# ---------------------------------------------
# RENTAL APARTMENT EXPERT SYSTEM (USER INPUT)
# ---------------------------------------------
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

# ---------------------------------------------------------5
# 1. SAMPLE DATASET (You can replace with real Berlin data)
# ---------------------------------------------------------
data = {
    "Apartment_ID": [1, 2, 3, 4, 5],
    "Rent": [550, 800, 1200, 650, 900],
    "Commute_Time": [18, 45, 60, 25, 40],
    "Room_Type": ["WG", "Studio", "1BHK", "WG", "Studio"],
    "Safety_Index": [8, 6, 4, 9, 7],
    "Amenities": [
        "Supermarket, Metro",
        "Bus Stop",
        "None",
        "Supermarket, Metro, Gym",
        "Metro"
    ]
}

df = pd.DataFrame(data)

# ---------------------------------------------------------
# 2. USER PREFERENCES (FROM INPUT)
# ---------------------------------------------------------
print("------ Rental Apartment Expert System ------")

while True:
    try:
        user_budget = float(input("Enter your maximum monthly budget (€): "))
        break
    except ValueError:
        print("Please enter a valid number for budget.")

while True:
    try:
        preferred_commute = float(input("Enter your maximum preferred commute time (minutes): "))
        break
    except ValueError:
        print("Please enter a valid number for commute time.")

preferred_room_type = input("Preferred room type (e.g., WG / Studio / 1BHK): ").strip()

amenities_input = input(
    "Enter required amenities (comma-separated, e.g., Supermarket, Metro) "
    "or press Enter for none: "
)
required_amenities = [a.strip() for a in amenities_input.split(",") if a.strip()]

if not required_amenities:
    # if user left it empty, we’ll just not score amenities strongly
    required_amenities = []

print("\nUser Preferences:")
print(f"  Budget: €{user_budget}")
print(f"  Preferred commute: {preferred_commute} mins")
print(f"  Room type: {preferred_room_type}")
print(f"  Required amenities: {required_amenities}\n")

# ---------------------------------------------------------
# 3. FEATURE ENGINEERING
# ---------------------------------------------------------
def count_required_amenities(amenity_str):
    if not required_amenities:
        return 0
    s = amenity_str.lower()
    return sum(1 for a in required_amenities if a.lower() in s)

df["Amenity_Match"] = df["Amenities"].apply(count_required_amenities)
df["RoomType_Match"] = (df["Room_Type"].str.lower() == preferred_room_type.lower()).astype(int)

# ---------------------------------------------------------
# 4. NORMALIZE NUMERIC FEATURES USING MinMaxScaler
# ---------------------------------------------------------
num_features = ["Rent", "Commute_Time", "Safety_Index"]
scaler = MinMaxScaler()
scaled = scaler.fit_transform(df[num_features])
scaled_df = pd.DataFrame(scaled, columns=[f"{c}_Scaled" for c in num_features])

df = pd.concat([df, scaled_df], axis=1)

# Invert Rent & Commute so higher score = better option
df["Rent_Score"] = 1 - df["Rent_Scaled"]
df["Commute_Score"] = 1 - df["Commute_Time_Scaled"]
df["Safety_Score"] = df["Safety_Index_Scaled"]

# Normalize amenities score
max_amenities = len(required_amenities) if required_amenities else 1
df["Amenity_Score"] = df["Amenity_Match"] / max_amenities

# ---------------------------------------------------------
# 5. WEIGHTED SCORING SYSTEM
# ---------------------------------------------------------
weights = {
    "Rent_Score": 0.30,        # 30%
    "Commute_Score": 0.25,     # 25%
    "Safety_Score": 0.20,      # 20%
    "RoomType_Match": 0.15,    # 15%
    "Amenity_Score": 0.10      # 10%
}

df["Score"] = (
    df["Rent_Score"]   * weights["Rent_Score"] +
    df["Commute_Score"] * weights["Commute_Score"] +
    df["Safety_Score"] * weights["Safety_Score"] +
    df["RoomType_Match"] * weights["RoomType_Match"] +
    df["Amenity_Score"] * weights["Amenity_Score"]
)

df["Score_%"] = (df["Score"] * 100).round(1)

# ---------------------------------------------------------
# 6. CLASSIFICATION BASED ON SCORE
# ---------------------------------------------------------
def classify(score_pct):
    if score_pct >= 80:
        return "Highly Suitable"
    elif score_pct >= 60:
        return "Suitable"
    else:
        return "Not Suitable"

df["Suitability"] = df["Score_%"].apply(classify)

# ---------------------------------------------------------
# 7. INTERPRETATION TEXT (EXPLANATIONS)
# ---------------------------------------------------------
def explain_row(row):
    expl = []

    # Budget
    if row["Rent"] <= user_budget:
        expl.append("Rent within budget")
    elif row["Rent"] <= user_budget * 1.1:
        expl.append("Rent slightly above budget")
    else:
        expl.append("Rent high vs budget")

    # Commute
    if row["Commute_Time"] <= preferred_commute:
        expl.append("Good commute time")
    elif row["Commute_Time"] <= preferred_commute + 15:
        expl.append("Commute acceptable")
    else:
        expl.append("Commute long")

    # Room type
    if row["RoomType_Match"] == 1:
        expl.append("Preferred room type")
    else:
        expl.append(f"Different room type ({row['Room_Type']})")

    # Safety
    if row["Safety_Index"] >= 8:
        expl.append("High safety area")
    elif row["Safety_Index"] >= 6:
        expl.append("Moderate safety")
    else:
        expl.append("Low safety rating")

    # Amenities
    if required_amenities:
        if row["Amenity_Match"] == max_amenities:
            expl.append("All key amenities present")
        elif row["Amenity_Match"] > 0:
            expl.append("Some key amenities present")
        else:
            expl.append("Key amenities missing")
    else:
        expl.append("No specific amenities required")

    return " | ".join(expl)

df["Explanation"] = df.apply(explain_row, axis=1)

# ---------------------------------------------------------
# 8. DISPLAY RESULTS
# ---------------------------------------------------------
print("=== Apartment Rankings (Using Normalized Weighted Scoring) ===\n")
print(
    df.sort_values(by="Score_%", ascending=False)[
        [
            "Apartment_ID", "Rent", "Commute_Time", "Room_Type",
            "Safety_Index", "Score_%", "Suitability"
        ]
    ]
)

print("\n=== Detailed Explanations ===\n")
for _, row in df.sort_values(by="Score_%", ascending=False).iterrows():
    print(f"Apartment {row['Apartment_ID']} → {row['Suitability']} (Score: {row['Score_%']}%)")
    print("Reason:", row["Explanation"])
    print("----------------------------------------------------------------")
    