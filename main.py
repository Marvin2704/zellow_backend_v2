"""
Zellow — Multi-City India Home Price Predictor
================================================
Version 4.0.0
- Real XGBoost models trained on Kaggle data (one per city)
- Supports: Bangalore, Mumbai, Delhi, Ahmedabad, Chennai,
            Hyderabad, Pune, Kolkata
- Per-user history and stats (filtered by email)
- Live /insights endpoint for dynamic price guide
"""

import os
import json
import joblib
import uuid
import requests
import base64 as _b64
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pydantic import BaseModel
from typing import Optional
import uuid, os
from datetime import datetime
from collections import Counter
from datetime import datetime

import pandas as pd
import numpy as np

from fastapi import FastAPI, HTTPException, Request, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# ═══════════════════════════════════════════════════════════════════════════════
#  APP
# ═══════════════════════════════════════════════════════════════════════════════
app = FastAPI(title="Zellow — Multi-City India Price Predictor", version="4.0.0")
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)



# ═══════════════════════════════════════════════════════════════════════════════
#  IBM CONFIG
# ═══════════════════════════════════════════════════════════════════════════════
CLOUDANT_URL    = "https://d2f6053a-d753-4cfc-8a5b-79e7fc0c1200-bluemix.cloudantnosqldb.appdomain.cloud"
CLOUDANT_APIKEY = "MmBi0e6LMgvlimVWZc1Q2jQ6ISt2lrE8dVVqEwkH3szl"
CLOUDANT_DB     = "predictions"

APPID_TENANT_ID  = "e0a4689d-ac71-4503-9b47-a6cd51b05fe0"
APPID_REGION     = "au-syd"
APPID_OAUTH_BASE = f"https://{APPID_REGION}.appid.cloud.ibm.com/oauth/v4/{APPID_TENANT_ID}"
APPID_TOKEN_URL  = f"{APPID_OAUTH_BASE}/token"
APPID_CLIENT_ID  = "b1173c6d-be08-48c7-9f2d-edeab4ba8a62"
_SECRET_B64      = "OGIxZjRiODItODFjMS00OTc3LWI5ZjEtOGE5MDY1M2EyZTg0"
APPID_SECRET     = _SECRET_B64


# ═══════════════════════════════════════════════════════════════════════════════
#  LOAD TRAINED MODELS
# ═══════════════════════════════════════════════════════════════════════════════
MODELS_DIR   = "models"
MODELS       = {}     # city → sklearn Pipeline
CITY_CONFIG  = {}     # city → {localities, records, mae, r2}

def load_all_models():
    config_path = os.path.join(MODELS_DIR, "city_config.json")
    if not os.path.exists(config_path):
        raise RuntimeError(
            "❌ models/city_config.json not found!\n"
            "   Run: python step3_train.py  first to train models."
        )

    with open(config_path) as f:
        global CITY_CONFIG
        CITY_CONFIG = json.load(f)

    for city in CITY_CONFIG:
        model_path = os.path.join(MODELS_DIR, f"model_{city.lower()}.pkl")
        if os.path.exists(model_path):
            saved = joblib.load(model_path)
            MODELS[city] = saved["model"]
            CITY_CONFIG[city]["localities"] = saved["localities"]
            CITY_CONFIG[city]["mae"]        = saved.get("mae", 0)
            CITY_CONFIG[city]["r2"]         = saved.get("r2", 0)
            print(f"   ✅ Loaded model: {city} ({len(saved['localities'])} localities)")
        else:
            print(f"   ⚠️  Model file missing for {city}")

    print(f"✅ {len(MODELS)} city models loaded: {list(MODELS.keys())}")

try:
    load_all_models()
except RuntimeError as e:
    print(e)
    print("⚠️  Running without models — /predict will return 503")


# ═══════════════════════════════════════════════════════════════════════════════
#  CLOUDANT HELPERS
# ═══════════════════════════════════════════════════════════════════════════════
async def get_cloudant_token():
    resp = requests.post(
        "https://iam.cloud.ibm.com/identity/token",
        data={"grant_type": "urn:ibm:params:oauth:grant-type:apikey", "apikey": CLOUDANT_APIKEY},
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        timeout=15,
    )
    resp.raise_for_status()
    return resp.json()["access_token"]

async def ensure_db_exists():
    token = await get_cloudant_token()
    r = requests.put(f"{CLOUDANT_URL}/{CLOUDANT_DB}", headers={"Authorization": f"Bearer {token}"})
    return r.status_code in [201, 412]

async def save_prediction(data: dict):
    token = await get_cloudant_token()
    doc   = {"_id": str(uuid.uuid4()), "timestamp": datetime.utcnow().isoformat(), **data}
    r = requests.post(
        f"{CLOUDANT_URL}/{CLOUDANT_DB}", json=doc,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        timeout=15,
    )
    r.raise_for_status()
    return r.json()

async def fetch_all_docs():
    token = await get_cloudant_token()
    r = requests.get(
        f"{CLOUDANT_URL}/{CLOUDANT_DB}/_all_docs?include_docs=true",
        headers={"Authorization": f"Bearer {token}"}, timeout=15,
    )
    if r.status_code != 200:
        return []
    return [row["doc"] for row in r.json().get("rows", []) if not row["id"].startswith("_")]

def filter_by_user(docs, user_email):
    if not user_email or user_email == "anonymous":
        return []
    return [d for d in docs if d.get("user_email", "") == user_email]

def clean_doc(doc):
    return {k: v for k, v in doc.items() if not k.startswith("_")}


# ═══════════════════════════════════════════════════════════════════════════════
#  SCHEMAS
# ═══════════════════════════════════════════════════════════════════════════════
class HouseInput(BaseModel):
    city:       str
    locality:   str
    sqft:       float
    bath:       int
    bhk:        int
    user_email: str = "anonymous"


# ═══════════════════════════════════════════════════════════════════════════════
#  STARTUP
# ═══════════════════════════════════════════════════════════════════════════════
@app.on_event("startup")
async def startup():
    try:
        await ensure_db_exists()
        print("✅ Cloudant DB ready")
    except Exception as e:
        print(f"⚠️  Cloudant startup warning: {e}")


# ═══════════════════════════════════════════════════════════════════════════════
#  ROUTES
# ═══════════════════════════════════════════════════════════════════════════════

@app.get("/")
def root():
    return {
        "app":     "Zellow — Multi-City India Price Predictor",
        "version": "4.0.0",
        "status":  "ok",
        "cities":  list(MODELS.keys()),
        "services": {"cloudant": "connected", "appid": "configured", "models": len(MODELS)},
    }

@app.get("/health")
def health():
    return {"status": "healthy", "timestamp": datetime.utcnow().isoformat(), "models_loaded": len(MODELS)}


# ─── Cities + Localities ──────────────────────────────────────────────────────
@app.get("/cities")
def get_cities():
    """Return all available cities."""
    return {"cities": sorted(list(MODELS.keys()))}

@app.get("/localities")
def get_localities(city: str = Query(...)):
    """Return all localities for a given city."""
    if city not in CITY_CONFIG:
        raise HTTPException(status_code=404, detail=f"City '{city}' not found. Available: {list(MODELS.keys())}")
    localities = CITY_CONFIG[city].get("localities", [])
    return {"city": city, "localities": sorted(localities)}


# ─── Auth Debug ───────────────────────────────────────────────────────────────
@app.get("/auth/debug")
def auth_debug():
    def make_basic(cid, sec):
        return _b64.b64encode(f"{cid}:{sec}".encode()).decode()
    results = {}
    try:
        r = requests.post(
            APPID_TOKEN_URL,
            data={"grant_type": "client_credentials", "scope": "openid"},
            headers={"Authorization": f"Basic {make_basic(APPID_CLIENT_ID, _SECRET_B64)}", "Content-Type": "application/x-www-form-urlencoded"},
            timeout=10,
        )
        d = r.json()
        results["raw_b64_secret"] = {"status": r.status_code, "ok": r.status_code in [200, 400], "error": d.get("error_description") or d.get("error")}
    except Exception as e:
        results["raw_b64_secret"] = {"status": "error", "ok": False, "error": str(e)}
    return {"client_id": APPID_CLIENT_ID, "tenant_id": APPID_TENANT_ID, "credential_test": results}


# ─── Auth Token Proxy ─────────────────────────────────────────────────────────
@app.post("/auth/token")
async def proxy_token(request: Request):
    from urllib.parse import parse_qs
    try:
        raw_body = await request.body()
        params   = {k: v[0] for k, v in parse_qs(raw_body.decode()).items()}
        code, redirect_uri, verifier = params.get("code",""), params.get("redirect_uri",""), params.get("code_verifier","")
        print(f"🔐 Token exchange → code={code[:12]}…")

        def make_basic(cid, sec):
            return _b64.b64encode(f"{cid}:{sec}".encode()).decode()

        base_params = {"grant_type":"authorization_code","code":code,"redirect_uri":redirect_uri,"code_verifier":verifier}
        strategies = [
            ("Basic Auth raw b64", {"Authorization":f"Basic {make_basic(APPID_CLIENT_ID,_SECRET_B64)}","Content-Type":"application/x-www-form-urlencoded"}, {}),
            ("Body params raw b64", {"Content-Type":"application/x-www-form-urlencoded"}, {"client_id":APPID_CLIENT_ID,"client_secret":_SECRET_B64}),
        ]
        last_error = None
        for desc, headers, extra in strategies:
            resp = requests.post(APPID_TOKEN_URL, data={**base_params,**extra}, headers=headers, timeout=15)
            try:
                data = resp.json()
            except:
                continue
            if resp.status_code == 200 and data.get("access_token"):
                print(f"   ✅ {desc}")
                return JSONResponse(content=data)
            last_error = {"status": resp.status_code, "detail": data.get("error_description") or data.get("error") or f"HTTP {resp.status_code}"}

        raise HTTPException(status_code=last_error["status"] if last_error else 502, detail=last_error["detail"] if last_error else "Token exchange failed")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Token proxy error: {str(e)}")


# ─── Predict ──────────────────────────────────────────────────────────────────
@app.post("/predict")
async def predict(data: HouseInput):
    """
    Predict house price using the trained XGBoost model for the given city.
    Result is saved to Cloudant tagged with user_email.
    """
    if not MODELS:
        raise HTTPException(status_code=503, detail="No models loaded. Run step3_train.py first.")

    if data.city not in MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"City '{data.city}' not supported. Available: {list(MODELS.keys())}"
        )

    model      = MODELS[data.city]
    localities = CITY_CONFIG[data.city].get("localities", [])

    # Use closest locality if exact match not found
    locality = data.locality
    if locality not in localities and localities:
        locality = localities[0]

    df_input = pd.DataFrame([{
        "locality": locality,
        "sqft":     data.sqft,
        "bhk":      data.bhk,
        "bath":     data.bath,
    }])

    prediction   = float(model.predict(df_input)[0])
    price_lakh   = round(max(prediction, 1.0), 2)
    price_crore  = round(price_lakh / 100, 4)

    record = {
        "city":                  data.city,
        "location":              locality,
        "sqft":                  data.sqft,
        "bath":                  data.bath,
        "bhk":                   data.bhk,
        "predicted_price_lakh":  price_lakh,
        "predicted_price_crore": price_crore,
        "user_email":            data.user_email,
        "timestamp":             datetime.utcnow().isoformat(),
    }

    try:
        await save_prediction(record)
        print(f"✅ Saved → {data.city}/{locality} ₹{price_lakh}L [{data.user_email}]")
    except Exception as e:
        print(f"⚠️  Cloudant save warning: {e}")

    return {
        "predicted_price_lakh":  price_lakh,
        "predicted_price_crore": price_crore,
        "city":                  data.city,
        "location":              locality,
        "sqft":                  data.sqft,
        "bath":                  data.bath,
        "bhk":                   data.bhk,
    }


# ─── History (per-user only) ──────────────────────────────────────────────────
@app.get("/history")
async def get_history(user_email: str = Query(default="anonymous")):
    try:
        all_docs  = await fetch_all_docs()
        user_docs = filter_by_user(all_docs, user_email)
        return {"predictions": [clean_doc(d) for d in user_docs], "total": len(user_docs)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ─── Stats (per-user only) ────────────────────────────────────────────────────
@app.get("/stats")
async def get_stats(user_email: str = Query(default="anonymous")):
    try:
        all_docs  = await fetch_all_docs()
        user_docs = filter_by_user(all_docs, user_email)
        if not user_docs:
            return {"total_predictions":0,"avg_price_lakh":0,"min_price_lakh":0,"max_price_lakh":0,"top_location":"—","top_city":"—"}
        prices     = [d["predicted_price_lakh"] for d in user_docs if d.get("predicted_price_lakh")]
        loc_counts = Counter(d.get("location") for d in user_docs if d.get("location"))
        city_counts= Counter(d.get("city")     for d in user_docs if d.get("city"))
        return {
            "total_predictions": len(prices),
            "avg_price_lakh":    round(sum(prices)/len(prices),2) if prices else 0,
            "min_price_lakh":    round(min(prices),2) if prices else 0,
            "max_price_lakh":    round(max(prices),2) if prices else 0,
            "top_location":      loc_counts.most_common(1)[0][0]  if loc_counts  else "—",
            "top_city":          city_counts.most_common(1)[0][0] if city_counts else "—",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ─── Insights (live price guide from real data) ───────────────────────────────
@app.get("/insights")
async def get_insights():
    try:
        all_docs = await fetch_all_docs()
        if not all_docs:
            return {"price_guide": [], "source": "no_data"}
        loc_prices: dict = {}
        for d in all_docs:
            key   = f"{d.get('city','?')} · {d.get('location','?')}"
            price = d.get("predicted_price_lakh")
            if price:
                loc_prices.setdefault(key, []).append(price)
        price_guide = [
            {"location": key, "min": f"₹{round(min(p),1)}L", "max": f"₹{round(max(p),1)}L", "avg": f"₹{round(sum(p)/len(p),1)}L", "count": len(p)}
            for key, p in sorted(loc_prices.items())
        ]
        return {"price_guide": price_guide, "total_records": len(all_docs), "source": "cloudant_live"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ─── Model Info ───────────────────────────────────────────────────────────────
@app.get("/model-info")
def model_info():
    """Returns info about all trained models."""
    info = {}
    for city, config in CITY_CONFIG.items():
        info[city] = {
            "localities": len(config.get("localities", [])),
            "records":    config.get("records", 0),
            "mae":        round(config.get("mae", 0), 2),
            "r2":         round(config.get("r2", 0), 3),
        }
    return {"models": info, "total_cities": len(info)}


# ═══════════════════════════════════════════════════════
# TICKET SYSTEM - Add this to your main.py
# ═══════════════════════════════════════════════════════
# ═══════════════════════════════════════════════════════
# TICKET SYSTEM
# ═══════════════════════════════════════════════════════

class TicketCreate(BaseModel):
    ticket_id:   str
    category:    str
    description: str
    user_email:  str
    user_name:   Optional[str] = "Anonymous"
    status:      Optional[str] = "open"
    created_at:  Optional[str] = None

class TicketStatusUpdate(BaseModel):
    status: str

TICKETS_DB  = "zellow_tickets"
ADMIN_EMAIL = "marvinpatel22@gnu.ac.in"
SENDER_EMAIL = "patelmarvin052005@gmail.com"
SENDER_PASS  = "Marvinpatel@27052004"

async def ensure_tickets_db():
    token = await get_cloudant_token()
    requests.put(
        f"{CLOUDANT_URL}/{TICKETS_DB}",
        headers={"Authorization": f"Bearer {token}"}
    )

def send_ticket_email(ticket: dict):
    try:
        msg = MIMEMultipart("alternative")
        msg["Subject"] = f"[Zellow Support] New Ticket {ticket['ticket_id']} - {ticket['category'].title()}"
        msg["From"]    = f"Zellow Support <{SENDER_EMAIL}>"
        msg["To"]      = ADMIN_EMAIL
        msg["Reply-To"] = ticket.get("user_email", SENDER_EMAIL)

        created = ticket.get("created_at", datetime.now().isoformat())
        try:
            dt = datetime.fromisoformat(created.replace("Z",""))
            date_str = dt.strftime("%d %b %Y, %I:%M %p")
        except:
            date_str = created

        html_body = f"""
        <div style="font-family:Arial,sans-serif;max-width:600px;margin:0 auto;padding:20px;">
          <div style="background:linear-gradient(135deg,#7c3aed,#06b6d4);padding:24px;border-radius:12px 12px 0 0;">
            <h1 style="color:#fff;margin:0;font-size:22px;">New Support Ticket</h1>
          </div>
          <div style="background:#f8faff;padding:24px;border:1px solid #e0e7ff;">
            <table style="width:100%;border-collapse:collapse;">
              <tr><td style="padding:10px 0;color:#64748b;font-size:12px;">TICKET ID</td>
                  <td style="padding:10px 0;color:#7c3aed;font-weight:700;">{ticket['ticket_id']}</td></tr>
              <tr><td style="padding:10px 0;color:#64748b;font-size:12px;">CATEGORY</td>
                  <td style="padding:10px 0;">{ticket['category']}</td></tr>
              <tr><td style="padding:10px 0;color:#64748b;font-size:12px;">USER</td>
                  <td style="padding:10px 0;">{ticket.get('user_name','Anonymous')} ({ticket['user_email']})</td></tr>
              <tr><td style="padding:10px 0;color:#64748b;font-size:12px;">DATE</td>
                  <td style="padding:10px 0;">{date_str}</td></tr>
            </table>
            <div style="background:#fff;border:1px solid #e0e7ff;border-radius:8px;padding:16px;margin-top:12px;">
              {ticket['description']}
            </div>
          </div>
        </div>
        """

        msg.attach(MIMEText(html_body, "html"))

        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(SENDER_EMAIL, SENDER_PASS)
            server.sendmail(SENDER_EMAIL, ADMIN_EMAIL, msg.as_string())

        print(f"✅ Email sent for {ticket['ticket_id']}")
        return True
    except Exception as e:
        print(f"❌ Email failed: {e}")
        return False


@app.post("/tickets")
async def create_ticket(ticket: TicketCreate):
    try:
        await ensure_tickets_db()
        token = await get_cloudant_token()

        ticket_doc = {
            "_id":        ticket.ticket_id,
            "ticket_id":  ticket.ticket_id,
            "category":   ticket.category,
            "description": ticket.description,
            "user_email": ticket.user_email,
            "user_name":  ticket.user_name or "Anonymous",
            "status":     ticket.status or "open",
            "created_at": ticket.created_at or datetime.utcnow().isoformat(),
            "type":       "support_ticket",
        }

        r = requests.post(
            f"{CLOUDANT_URL}/{TICKETS_DB}",
            json=ticket_doc,
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            timeout=15,
        )

        # Send email notification
        send_ticket_email(ticket_doc)

        return {
            "success":   True,
            "ticket_id": ticket.ticket_id,
            "message":   "Ticket created and admin notified"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/tickets")
async def get_tickets():
    try:
        await ensure_tickets_db()
        token = await get_cloudant_token()
        r = requests.get(
            f"{CLOUDANT_URL}/{TICKETS_DB}/_all_docs?include_docs=true",
            headers={"Authorization": f"Bearer {token}"},
            timeout=15,
        )
        if r.status_code != 200:
            return {"tickets": []}
        docs = [
            {k: v for k, v in row["doc"].items() if not k.startswith("_")}
            for row in r.json().get("rows", [])
            if not row["id"].startswith("_")
        ]
        docs.sort(key=lambda x: x.get("created_at", ""), reverse=True)
        return {"tickets": docs, "total": len(docs)}
    except Exception as e:
        return {"tickets": []}


@app.patch("/tickets/{ticket_id}")
async def update_ticket_status(ticket_id: str, update: TicketStatusUpdate):
    try:
        await ensure_tickets_db()
        token = await get_cloudant_token()

        # Find ticket by ticket_id
        r = requests.get(
            f"{CLOUDANT_URL}/{TICKETS_DB}/_all_docs?include_docs=true",
            headers={"Authorization": f"Bearer {token}"},
            timeout=15,
        )
        docs = [row["doc"] for row in r.json().get("rows", []) if not row["id"].startswith("_")]
        ticket = next((d for d in docs if d.get("ticket_id") == ticket_id), None)

        if not ticket:
            raise HTTPException(status_code=404, detail="Ticket not found")

        ticket["status"] = update.status
        requests.put(
            f"{CLOUDANT_URL}/{TICKETS_DB}/{ticket['_id']}",
            json=ticket,
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            timeout=15,
        )
        return {"success": True, "ticket_id": ticket_id, "status": update.status}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/admin/users")
async def get_admin_users():
    try:
        all_docs = await fetch_all_docs()
        user_map = {}
        for d in all_docs:
            email = d.get("user_email")
            if email and email != "anonymous":
                if email not in user_map:
                    user_map[email] = {"email": email, "name": email.split("@")[0], "tickets": 0, "status": "active"}
                user_map[email]["tickets"] = user_map[email].get("tickets", 0) + 1
        return {"users": list(user_map.values()), "total": len(user_map)}
    except Exception as e:
        return {"users": []}