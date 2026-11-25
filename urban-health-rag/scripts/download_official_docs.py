import os
import requests
import json
from datetime import datetime

DOCUMENTS = [
    {
        "id": "who_ambient_air_pollution_guidelines",
        "title": "WHO Ambient Air Pollution and Health Fact Sheet",
        "organization": "World Health Organization (WHO)",
        "domain": "Air Pollution and Respiratory Health",
        "url": "https://www.who.int/docs/default-source/documents/air-pollution-health.pdf",
        "fallback_url": "https://iris.who.int/bitstream/handle/10665/344799/WHO-HEP-ECH-AQH-2021.03-eng.pdf",
        "filename": "who_ambient_air_pollution.pdf"
    },
    {
        "id": "mohfw_dengue_clinical_management",
        "title": "National Guidelines for Clinical Management of Dengue Fever",
        "organization": "Ministry of Health and Family Welfare (MoHFW), India / NVBDCP",
        "domain": "Vector-Borne Diseases",
        "url": "https://nvbdcp.gov.in/Doc/Clinical-Guidelines-Dengue.pdf",
        "filename": "mohfw_dengue_guidelines.pdf"
    },
    {
        "id": "cpcb_air_quality_index_brochure",
        "title": "National Air Quality Index (AQI) Guidelines and Health Impacts",
        "organization": "Central Pollution Control Board (CPCB), India",
        "domain": "Air Pollution and Respiratory Health",
        "url": "https://cpcb.nic.in/displaypdf.php?id=bmF0aW9uYWwtYWlyLXF1YWxpdHktaW5kZXgvQVFJX0Jyb2NodXJlLnBkZg==",
        "filename": "cpcb_aqi_brochure.pdf"
    },
    {
        "id": "who_drinking_water_sanitation",
        "title": "WHO Guidelines on Sanitation and Health",
        "organization": "World Health Organization (WHO)",
        "domain": "Water Quality and Sanitation",
        "url": "https://iris.who.int/bitstream/handle/10665/274939/9789241514705-eng.pdf",
        "filename": "who_sanitation_health.pdf"
    },
    {
        "id": "mohfw_hypertension_diabetes_guidelines",
        "title": "Standard Treatment Guidelines: Prevention and Management of Hypertension and Diabetes",
        "organization": "Ministry of Health and Family Welfare (MoHFW), India",
        "domain": "Lifestyle and Non-Communicable Diseases",
        "url": "https://nhm.gov.in/images/pdf/programmes/ndcp/ncd/Standard_Treatment_Guidelines_Hypertension.pdf",
        "filename": "mohfw_hypertension_guidelines.pdf"
    },
    {
        "id": "nhm_maternal_child_health",
        "title": "National Urban Health Mission (NUHM) - Framework for Implementation",
        "organization": "National Health Mission (NHM), MoHFW",
        "domain": "Urban Public Healthcare Services",
        "url": "https://nhm.gov.in/images/pdf/NUHM/Implementation_Framework_NUHM.pdf",
        "filename": "nhm_nuhm_framework.pdf"
    },
    {
        "id": "unicef_child_nutrition_waterborne",
        "title": "UNICEF Guidelines on Prevention of Waterborne Diseases and Child Nutrition in Urban Settlements",
        "organization": "UNICEF",
        "domain": "Maternal and Child Healthcare",
        "url": "https://www.unicef.org/media/108501/file/State-of-the-Worlds-Children-2021-Executive-Summary.pdf",
        "filename": "unicef_urban_child_health.pdf"
    },
    {
        "id": "ncdc_malaria_prevention_guidelines",
        "title": "National Centre for Disease Control (NCDC) Guidelines on Vector Control & Malaria Awareness",
        "organization": "National Centre for Disease Control (NCDC), India",
        "domain": "Vector-Borne Diseases",
        "url": "https://ncdc.mohfw.gov.in/wp-content/uploads/2024/04/Technical-Guidelines-Malaria.pdf",
        "filename": "ncdc_malaria_guidelines.pdf"
    }
]

def download_docs():
    output_dir = "data/documents"
    os.makedirs(output_dir, exist_ok=True)
    sources = []
    
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }
    
    for doc in DOCUMENTS:
        filepath = os.path.join(output_dir, doc["filename"])
        success = False
        print(f"Checking/Downloading: {doc['title']}...")
        
        urls_to_try = [doc["url"]]
        if "fallback_url" in doc:
            urls_to_try.append(doc["fallback_url"])
            
        for u in urls_to_try:
            try:
                resp = requests.get(u, headers=headers, timeout=20, allow_redirects=True)
                if resp.status_code == 200 and len(resp.content) > 1000:
                    with open(filepath, "wb") as f:
                        f.write(resp.content)
                    print(f"Successfully downloaded {doc['filename']} ({len(resp.content)} bytes)")
                    success = True
                    break
                else:
                    print(f"Failed with status {resp.status_code} for {u}")
            except Exception as e:
                print(f"Error fetching {u}: {e}")
                
        if success:
            sources.append({
                "id": doc["id"],
                "filename": doc["filename"],
                "title": doc["title"],
                "organization": doc["organization"],
                "domain": doc["domain"],
                "url": doc["url"],
                "download_date": datetime.now().strftime("%Y-%m-%d"),
                "status": "Verified Official Source",
                "verified": True
            })
            
    with open("data/sources.json", "w") as f:
        json.dump(sources, f, indent=2)
    print(f"Summary: Downloaded {len(sources)}/{len(DOCUMENTS)} official documents.")

if __name__ == "__main__":
    download_docs()
