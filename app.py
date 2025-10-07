import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re

# --- 1. CORPUS FOR GENERATIVE AI (RAG) ---
# This corpus contains safety guidelines and best practices for factories.
corpus = [
    "Ensure all machinery with moving parts is equipped with proper safety guards, shields, or covers to prevent worker contact and entanglement. Guards must be secure and require a tool for removal.",
    "Implement a comprehensive Lockout/Tagout (LOTO) program for all equipment maintenance and servicing. Authorized employees must be trained to isolate energy sources before starting work.",
    "Maintain clear and unobstructed walkways and emergency exits. Floors should be kept clean, dry, and free of slip, trip, and fall hazards. Mark pedestrian walkways clearly.",
    "Provide appropriate Personal Protective Equipment (PPE) such as safety glasses, hard hats, gloves, and steel-toed boots. Ensure employees are trained on its proper use, maintenance, and disposal.",
    "Store all chemicals in designated, well-ventilated areas and in appropriate, clearly labeled containers. Safety Data Sheets (SDS) for all hazardous materials must be readily accessible.",
    "Develop and practice an emergency action plan that includes procedures for fire evacuation, medical emergencies, and chemical spills. Conduct regular drills and training sessions.",
    "Ensure all electrical wiring and equipment complies with safety standards. Cords and cables should be protected from damage. Avoid overloading circuits and use Ground Fault Circuit Interrupters (GFCIs) in wet locations.",
    "Provide comprehensive safety training for all new employees and regular refresher courses for existing staff. Training should cover specific job hazards, emergency procedures, and safe work practices.",
    "Establish a system for reporting all accidents, incidents, and near-misses. Investigate these events to identify root causes and implement corrective actions to prevent recurrence.",
    "Promote good housekeeping practices. A clean and organized workspace reduces the risk of accidents. Dispose of waste and scrap materials in designated containers.",
    "Ergonomics in the workplace is crucial. Design workstations and tasks to fit the employee, reducing strain and the risk of musculoskeletal disorders. Provide adjustable equipment and encourage regular breaks.",
    "Fire prevention is critical. Install and maintain smoke detectors, fire alarms, and fire extinguishers. Ensure employees know the locations and types of extinguishers and how to use them.",
    "Forklift and powered industrial truck operators must be trained, evaluated, and certified. Daily pre-operation inspections are mandatory. Establish safe routes for vehicle traffic.",
    "Ensure adequate lighting in all work areas to prevent eye strain and improve visibility, reducing the risk of errors and accidents.",
    "Control exposure to harmful dust, fumes, and vapors through proper ventilation, engineering controls, and respiratory protection when necessary.",
    "Confined spaces like tanks, silos, and pits pose serious risks. Entry should be by permit only, with trained attendants and proper atmospheric testing and rescue plans in place.",
    "Machine operators must be thoroughly trained on the specific equipment they use, including safety features, operating procedures, and emergency shutdown protocols.",
    "Noise control measures should be implemented in areas with high decibel levels. This can include engineering controls like sound-dampening materials or administrative controls, along with mandatory hearing protection.",
    "Working at heights requires fall protection systems, such as guardrails, safety nets, or personal fall arrest systems (harnesses and lanyards). Scaffolds and ladders must be inspected and used correctly.",
    "First aid kits must be readily available and well-stocked. Have trained first aid providers on-site for immediate response to injuries."
]


# --- 2. RULE-BASED EXPERT SYSTEM ---
# This dictionary contains 30 rules for identifying specific risks based on 'yes'/'no' inputs.
knowledge_base = {
    # Machinery and Equipment
    "machine_guards_missing": "High Risk: Exposed moving parts can cause severe entanglement, crushing, or amputation injuries.",
    "loto_program_absent": "Critical Risk: Performing maintenance without energy isolation can lead to unexpected startup, causing electrocution, burns, or mechanical injuries.",
    "improper_equipment_use": "High Risk: Using tools or machinery for unintended purposes can lead to equipment failure and operator injury.",
    "no_emergency_stops": "Critical Risk: Lack of accessible emergency stops prevents quick shutdown during a malfunction, increasing injury severity.",
    "forklift_untrained_operators": "High Risk: Untrained forklift operators can cause collisions, tipovers, and pedestrian accidents.",

    # Slips, Trips, and Falls
    "obstructed_walkways": "Medium Risk: Cluttered walkways are a primary cause of trips and falls, leading to sprains, fractures, and head injuries.",
    "poor_housekeeping": "Medium Risk: General untidiness and spills increase the likelihood of slips, trips, and fire hazards.",
    "unmarked_floor_hazards": "Medium Risk: Unmarked wet floors, steps, or changes in elevation can lead to unexpected falls.",
    "inadequate_lighting": "Medium Risk: Poor lighting can obscure hazards and lead to eye strain, fatigue, and accidents.",
    "no_fall_protection": "Critical Risk: Working at heights without guardrails or personal fall arrest systems can result in fatal falls.",

    # Chemical and Fire Safety
    "improper_chemical_storage": "High Risk: Storing incompatible chemicals together can cause violent reactions, fires, or toxic gas release.",
    "sds_unavailable": "High Risk: Without Safety Data Sheets, employees lack crucial information for handling hazardous materials safely and responding to spills.",
    "fire_exits_blocked": "Critical Risk: Blocked or locked exits can trap employees during a fire or other emergency evacuation.",
    "flammables_near_ignition": "High Risk: Storing flammable materials near heat or spark sources is a leading cause of industrial fires.",
    "inadequate_ventilation": "Medium Risk: Poor ventilation can lead to the buildup of toxic fumes or flammable vapors, posing health and explosion risks.",

    # PPE and Training
    "ppe_not_provided": "High Risk: Lack of appropriate PPE exposes workers directly to hazards like chemical splashes, flying debris, and falling objects.",
    "ppe_not_used": "High Risk: Failure to use provided PPE negates protection, leading to preventable injuries.",
    "training_inadequate": "High Risk: Insufficient training means employees may not recognize hazards or know safe work procedures, leading to errors and injuries.",
    "no_emergency_drills": "Medium Risk: Without regular drills, employees may not know how to respond effectively during a real emergency, causing panic and delays.",
    "no_incident_reporting": "High Risk: Not reporting near-misses prevents the identification of underlying hazards, allowing conditions for a serious accident to persist.",

    # Electrical and Ergonomics
    "damaged_wiring": "High Risk: Frayed or exposed electrical wires can cause electric shock, burns, and are a significant fire ignition source.",
    "circuits_overloaded": "Medium Risk: Overloading circuits can cause overheating and lead to electrical fires.",
    "no_gfcis_in_wet_areas": "High Risk: Lack of Ground Fault Circuit Interrupters in wet locations increases the risk of severe electric shock.",
    "poor_ergonomics": "Medium Risk: Awkward postures and repetitive motions can lead to chronic musculoskeletal disorders (MSDs).",
    "manual_heavy_lifting": "Medium Risk: Improper manual lifting of heavy loads can cause back injuries and strains.",

    # General Safety
    "confined_space_no_permit": "Critical Risk: Uncontrolled entry into confined spaces can lead to asphyxiation or exposure to toxic atmospheres.",
    "noise_levels_high": "Medium Risk: Prolonged exposure to high noise levels can cause permanent hearing loss.",
    "first_aid_inaccessible": "Medium Risk: Inaccessible or poorly stocked first aid kits delay response to injuries, potentially worsening the outcome.",
    "workplace_violence_risk": "High Risk: Lack of a prevention program can expose workers to threats, harassment, or physical assault.",
    "insufficient_supervision": "Medium Risk: Inadequate supervision, especially for new workers, can lead to unsafe practices and accidents."
}

def expert_system(inputs):
    """Processes user inputs against the knowledge base to identify risks."""
    risks = []
    for key, value in inputs.items():
        if value:  # If the user checks a box (indicating a problem)
            if key in knowledge_base:
                risks.append(knowledge_base[key])
    return risks

# --- 3. RETRIEVAL-AUGMENTED GENERATION (RAG) COMPONENT ---

def preprocess_text_simple(text):
    """
    A simple text preprocessing function that converts to lowercase,
    removes non-alphabetic characters, and filters out a basic list of stopwords.
    """
    # A basic list of common English stopwords
    stop_words = set([
        'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', 'your',
        'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she', 'her',
        'hers', 'herself', 'it', 'its', 'itself', 'they', 'them', 'their', 'theirs',
        'themselves', 'what', 'which', 'who', 'whom', 'this', 'that', 'these', 'those',
        'am', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had',
        'having', 'do', 'does', 'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if',
        'or', 'because', 'as', 'until', 'while', 'of', 'at', 'by', 'for', 'with',
        'about', 'against', 'between', 'into', 'through', 'during', 'before', 'after',
        'above', 'below', 'to', 'from', 'up', 'down', 'in', 'out', 'on', 'off', 'over',
        'under', 'again', 'further', 'then', 'once', 'here', 'there', 'when', 'where',
        'why', 'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other',
        'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too',
        'very', 's', 't', 'can', 'will', 'just', 'don', 'should', 'now'
    ])
    
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)  # Remove punctuation and numbers
    tokens = text.split()
    filtered_tokens = [word for word in tokens if word not in stop_words]
    return " ".join(filtered_tokens)

# Preprocess the corpus once
preprocessed_corpus = [preprocess_text_simple(doc) for doc in corpus]
vectorizer = TfidfVectorizer()
corpus_vectors = vectorizer.fit_transform(preprocessed_corpus)

def get_recommendations(query, top_n=3):
    """
    Retrieves the most relevant safety recommendations from the corpus based on a user query.
    """
    if not query.strip():
        return []

    query_preprocessed = preprocess_text_simple(query)
    query_vector = vectorizer.transform([query_preprocessed])

    similarities = cosine_similarity(query_vector, corpus_vectors).flatten()
    top_indices = similarities.argsort()[-top_n:][::-1]

    # Return documents only if they have a similarity score above a certain threshold
    return [corpus[i] for i in top_indices if similarities[i] > 0.1]


# --- 4. STREAMLIT USER INTERFACE ---

st.set_page_config(layout="wide", page_title="Factory Safety Risk Assessment")

st.title("Hybrid Expert System for Factory Safety Risk Assessment")
st.markdown("""
This tool combines a **rule-based expert system** with **AI-powered recommendations** to help you identify and mitigate safety risks in your factory.
- **Step 1:** Complete the checklist in the sidebar to identify common hazards based on established safety rules.
- **Step 2:** Describe a specific safety concern or area in the main panel to get tailored recommendations from a safety knowledge base.
""")

st.sidebar.header("Step 1: Rule-Based Safety Checklist")
st.sidebar.markdown("Check the boxes that represent issues present in your facility.")

# Create checkboxes for the expert system
user_inputs = {
    "machine_guards_missing": st.sidebar.checkbox("Machinery guards are missing or inadequate"),
    "loto_program_absent": st.sidebar.checkbox("No Lockout/Tagout (LOTO) program is in place"),
    "no_emergency_stops": st.sidebar.checkbox("Emergency stops are not available or accessible"),
    "obstructed_walkways": st.sidebar.checkbox("Walkways or fire exits are obstructed"),
    "poor_housekeeping": st.sidebar.checkbox("Poor housekeeping (clutter, spills, waste)"),
    "no_fall_protection": st.sidebar.checkbox("Work at height is performed without fall protection"),
    "improper_chemical_storage": st.sidebar.checkbox("Chemicals are stored improperly"),
    "sds_unavailable": st.sidebar.checkbox("Safety Data Sheets (SDS) are not available"),
    "fire_exits_blocked": st.sidebar.checkbox("Fire exits are blocked or locked"),
    "ppe_not_used": st.sidebar.checkbox("Employees are not using required PPE"),
    "training_inadequate": st.sidebar.checkbox("Safety training is inadequate or outdated"),
    "damaged_wiring": st.sidebar.checkbox("Electrical wiring is damaged or exposed"),
    "poor_ergonomics": st.sidebar.checkbox("Workstations have poor ergonomic design"),
    "forklift_untrained_operators": st.sidebar.checkbox("Forklift operators are not certified"),
    "inadequate_lighting": st.sidebar.checkbox("Work areas have insufficient lighting"),
    "improper_equipment_use": st.sidebar.checkbox("Tools/equipment are used for unintended tasks"),
    "unmarked_floor_hazards": st.sidebar.checkbox("Floor hazards (e.g., wet spots) are not marked"),
    "flammables_near_ignition": st.sidebar.checkbox("Flammables are near ignition sources"),
    "inadequate_ventilation": st.sidebar.checkbox("Work areas have inadequate ventilation"),
    "ppe_not_provided": st.sidebar.checkbox("Required PPE is not provided to employees"),
    "no_emergency_drills": st.sidebar.checkbox("No emergency drills are conducted"),
    "no_incident_reporting": st.sidebar.checkbox("There is no system for reporting near-misses"),
    "circuits_overloaded": st.sidebar.checkbox("Electrical circuits are overloaded"),
    "no_gfcis_in_wet_areas": st.sidebar.checkbox("No GFCIs are used in wet areas"),
    "manual_heavy_lifting": st.sidebar.checkbox("Workers perform improper heavy lifting"),
    "confined_space_no_permit": st.sidebar.checkbox("Confined space entry occurs without a permit"),
    "noise_levels_high": st.sidebar.checkbox("Noise levels are excessively high"),
    "first_aid_inaccessible": st.sidebar.checkbox("First aid kits are not readily accessible"),
    "workplace_violence_risk": st.sidebar.checkbox("No workplace violence prevention policy exists"),
    "insufficient_supervision": st.sidebar.checkbox("There is a lack of adequate supervision")
}

# Main panel for Assessment Results
st.header("Assessment Results")

# Display Rule-Based System Output
with st.expander("Rule-Based Risk Identification", expanded=True):
    identified_risks = expert_system(user_inputs)
    if identified_risks:
        st.error("The following risks have been identified based on your checklist answers:")
        for i, risk in enumerate(identified_risks, 1):
            st.markdown(f"{i}. {risk}")
    else:
        st.success("No high-priority risks were identified from the checklist. Continue to the AI recommendation section for further analysis.")

# Display RAG Output
st.header("Step 2: AI-Powered Safety Recommendations")
st.info("Describe a safety concern, task, or area in your factory to receive relevant recommendations from our knowledge base.")

user_query = st.text_area(
    "For example: 'How to safely handle chemical drums' or 'risks of welding in a small room'",
    height=100
)

if st.button("Get AI Recommendations"):
    with st.expander("Recommendations from Safety Corpus", expanded=True):
        recommendations = get_recommendations(user_query)
        if recommendations:
            st.success("Found relevant information in the safety corpus:")
            for i, rec in enumerate(recommendations, 1):
                st.markdown(f"**Recommendation {i}:**")
                st.write(rec)
        elif not user_query.strip():
            st.warning("Please enter a description of your safety concern.")
        else:
            st.warning("No highly relevant recommendations found. Please try rephrasing your query.")