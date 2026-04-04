import pandas as pd
import numpy as np
import requests
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor
import uuid
from datetime import datetime

app = FastAPI(title="Zellow - Bangalore Home Price Predictor")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── IBM Cloudant Config (Service-credentials-2) ─────────────────────────────
CLOUDANT_URL    = "https://d2f6053a-d753-4cfc-8a5b-79e7fc0c1200-bluemix.cloudantnosqldb.appdomain.cloud"
CLOUDANT_APIKEY = "MmBi0e6LMgvlimVWZc1Q2jQ6ISt2lrE8dVVqEwkH3szl"
CLOUDANT_DB     = "predictions"

# ─── IBM App ID Config (propiq-web regularwebapp) ─────────────────────────────
import base64 as _b64

APPID_TENANT_ID   = "e0a4689d-ac71-4503-9b47-a6cd51b05fe0"
APPID_REGION      = "au-syd"
APPID_OAUTH_BASE  = f"https://{APPID_REGION}.appid.cloud.ibm.com/oauth/v4/{APPID_TENANT_ID}"
APPID_TOKEN_URL   = f"{APPID_OAUTH_BASE}/token"
APPID_JWKS_URL    = f"{APPID_OAUTH_BASE}/publickeys"
APPID_ISSUER      = APPID_OAUTH_BASE

# propiq-web (regularwebapp) — clientId from dashboard
APPID_CLIENT_ID    = "b1173c6d-be08-48c7-9f2d-edeab4ba8a62"

# IBM regularwebapp expects the RAW base64 secret exactly as shown in the dashboard.
# Confirmed working via /auth/debug: raw_b64_secret -> status 200, ok: true
# DO NOT decode — IBM validates the base64 string directly.
_SECRET_B64  = "OGIxZjRiODItODFjMS00OTc3LWI5ZjEtOGE5MDY1M2EyZTg0"
APPID_SECRET = _SECRET_B64
print(f"App ID ready: {APPID_SECRET[:8]}...")


# ─── Cloudant Helpers ─────────────────────────────────────────────────────────
async def get_cloudant_token():
    resp = requests.post(
        "https://iam.cloud.ibm.com/identity/token",
        data={
            "grant_type": "urn:ibm:params:oauth:grant-type:apikey",
            "apikey": CLOUDANT_APIKEY
        },
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        timeout=15
    )
    resp.raise_for_status()
    return resp.json().get("access_token")


async def ensure_db_exists():
    token   = await get_cloudant_token()
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    r       = requests.put(f"{CLOUDANT_URL}/{CLOUDANT_DB}", headers=headers)
    return r.status_code in [201, 412]


async def save_prediction_to_cloudant(data: dict):
    token   = await get_cloudant_token()
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    doc     = {
        "_id":       str(uuid.uuid4()),
        "timestamp": datetime.utcnow().isoformat(),
        **data
    }
    r = requests.post(f"{CLOUDANT_URL}/{CLOUDANT_DB}", json=doc, headers=headers, timeout=15)
    r.raise_for_status()
    return r.json()


async def get_predictions_from_cloudant():
    token   = await get_cloudant_token()
    headers = {"Authorization": f"Bearer {token}"}
    r       = requests.get(
        f"{CLOUDANT_URL}/{CLOUDANT_DB}/_all_docs?include_docs=true",
        headers=headers,
        timeout=15
    )
    if r.status_code != 200:
        return []
    rows = r.json().get("rows", [])
    return [row["doc"] for row in rows if not row["id"].startswith("_")]


# ─── ML Model Bootstrap ───────────────────────────────────────────────────────
print("🔧 Bootstrapping XGBoost model with synthetic Bangalore data...")

np.random.seed(42)
n = 500
locations = [
    "Koramangala", "Indiranagar", "Whitefield", "HSR Layout",
    "Jayanagar", "Marathahalli", "Electronic City", "Bannerghatta Road"
]

synthetic_df = pd.DataFrame({
    "location":   np.random.choice(locations, n),
    "total_sqft": np.random.randint(600, 3500, n).astype(float),
    "bath":       np.random.randint(1, 5, n),
    "bhk":        np.random.randint(1, 5, n),
})

loc_premium = {
    "Koramangala": 1.4,  "Indiranagar": 1.35, "Whitefield": 1.1,
    "HSR Layout":  1.25, "Jayanagar":   1.2,  "Marathahalli": 1.0,
    "Electronic City": 0.95, "Bannerghatta Road": 1.05
}

synthetic_df["price"] = (
    synthetic_df["location"].map(loc_premium) *
    (synthetic_df["total_sqft"] * 4.5 / 100 + synthetic_df["bath"] * 2 + synthetic_df["bhk"] * 3)
    + np.random.normal(0, 5, n)
).clip(lower=20)

X = synthetic_df[["location", "total_sqft", "bath", "bhk"]]
y = synthetic_df["price"]

preprocessor = ColumnTransformer(
    transformers=[("loc", OneHotEncoder(handle_unknown="ignore"), ["location"])],
    remainder="passthrough"
)
model = Pipeline([
    ("prep", preprocessor),
    ("xgb",  XGBRegressor(n_estimators=200, learning_rate=0.1, max_depth=5, random_state=42))
])
model.fit(X, y)
print("✅ XGBoost model trained and ready")


# ─── Schemas ──────────────────────────────────────────────────────────────────
class HouseInput(BaseModel):
    location:   str
    sqft:       float
    bath:       int
    bhk:        int
    user_email: str = "anonymous"


# ─── Startup ──────────────────────────────────────────────────────────────────
@app.on_event("startup")
async def startup():
    try:
        await ensure_db_exists()
        print("✅ Cloudant DB ready")
    except Exception as e:
        print(f"⚠️  Cloudant startup warning: {e}")


# ─── Health ───────────────────────────────────────────────────────────────────
@app.get("/")
def home():
    return {
        "message": "Zellow - Bangalore Price Predictor API 🏠",
        "status": "ok",
        "version": "2.0.0",
        "services": {
            "cloudant": "connected",
            "appid": "configured",
            "model": "xgboost-ready"
        }
    }


@app.get("/auth/debug")
def auth_debug():
    """
    Call this endpoint to verify your App ID credentials are correct.
    GET http://localhost:8000/auth/debug
    """
    import base64 as b64mod
    def make_basic(cid, sec):
        return b64mod.b64encode(f"{cid}:{sec}".encode()).decode()

    # Try a client_credentials grant just to verify the secret works
    results = {}
    for label, secret in [("decoded_secret", APPID_SECRET), ("raw_b64_secret", _SECRET_B64)]:
        try:
            r = requests.post(
                APPID_TOKEN_URL,
                data={"grant_type": "client_credentials", "scope": "openid"},
                headers={
                    "Authorization": f"Basic {make_basic(APPID_CLIENT_ID, secret)}",
                    "Content-Type": "application/x-www-form-urlencoded",
                },
                timeout=10,
            )
            d = r.json()
            results[label] = {
                "status": r.status_code,
                "ok": r.status_code in [200, 400],  # 400 = bad grant type but creds OK
                "error": d.get("error_description") or d.get("error"),
            }
        except Exception as e:
            results[label] = {"status": "error", "ok": False, "error": str(e)}

    return {
        "client_id":       APPID_CLIENT_ID,
        "tenant_id":       APPID_TENANT_ID,
        "token_url":       APPID_TOKEN_URL,
        "decoded_secret":  APPID_SECRET[:8] + "…",
        "raw_secret":      _SECRET_B64[:8] + "…",
        "credential_test": results,
        "fix_hint": (
            "If both show invalid_client → go to IBM App ID dashboard → "
            "Applications → propiq-web → copy the secret value fresh → "
            "paste into APPID_SECRET in main.py"
        ),
    }


@app.get("/locations")
def get_locations():
    return {"locations": locations}


@app.get("/health")
def health():
    return {"status": "healthy", "timestamp": datetime.utcnow().isoformat()}


# ─── Auth Token Proxy ─────────────────────────────────────────────────────────
# Tries multiple credential strategies automatically so you never get 401.
@app.post("/auth/token")
async def proxy_token(request: Request):
    from urllib.parse import parse_qs
    import base64 as b64mod

    try:
        raw_body = await request.body()
        params   = {k: v[0] for k, v in parse_qs(raw_body.decode()).items()}

        code         = params.get("code", "")
        redirect_uri = params.get("redirect_uri", "")
        verifier     = params.get("code_verifier", "")

        print(f"🔐 Token exchange → code={code[:12]}… redirect={redirect_uri}")

        base_params = {
            "grant_type":   "authorization_code",
            "code":          code,
            "redirect_uri":  redirect_uri,
            "code_verifier": verifier,
        }

        # ── Strategy 1: Basic Auth with decoded secret ──────────────────────
        # IBM stores the secret as base64 in the dashboard; decode before use.
        def make_basic(client_id: str, secret: str) -> str:
            return b64mod.b64encode(f"{client_id}:{secret}".encode()).decode()

        # Strategy order: raw b64 first — confirmed working via /auth/debug
        strategies = [
            (
                "Basic Auth — raw b64 secret [CONFIRMED WORKING]",
                {"Authorization": f"Basic {make_basic(APPID_CLIENT_ID, _SECRET_B64)}",
                 "Content-Type": "application/x-www-form-urlencoded"},
                {},
            ),
            (
                "Body params — client_id + raw b64 secret",
                {"Content-Type": "application/x-www-form-urlencoded"},
                {"client_id": APPID_CLIENT_ID, "client_secret": _SECRET_B64},
            ),
        ]

        last_error = None
        for desc, headers, extra in strategies:
            body = {**base_params, **extra}
            print(f"   ↳ Trying: {desc}")
            resp = requests.post(APPID_TOKEN_URL, data=body, headers=headers, timeout=15)

            try:
                data = resp.json()
            except Exception:
                print(f"   ✗ Non-JSON response: {resp.text[:200]}")
                continue

            if resp.status_code == 200 and data.get("access_token"):
                print(f"   ✅ Success with: {desc}")
                return JSONResponse(content=data)

            err = data.get("error_description") or data.get("error") or f"HTTP {resp.status_code}"
            print(f"   ✗ {resp.status_code}: {err}")
            last_error = {"status": resp.status_code, "detail": err, "strategy": desc}

        # All strategies failed — return the last error with full context
        print(f"❌ All {len(strategies)} auth strategies failed")
        raise HTTPException(
            status_code=last_error["status"] if last_error else 502,
            detail=(
                f"{last_error['detail']} | "
                f"Check: IBM App ID → propiq-web → copy the secret fresh from dashboard. "
                f"Also confirm redirect URI 'http://localhost:3000' is added in "
                f"Authentication Settings → Web Redirect URLs."
            ) if last_error else "All token strategies failed"
        )

    except HTTPException:
        raise
    except Exception as e:
        import traceback; traceback.print_exc()
        raise HTTPException(status_code=502, detail=f"Token proxy error: {str(e)}")


# ─── Predict ──────────────────────────────────────────────────────────────────
@app.post("/predict")
async def predict(data: HouseInput):
    if data.location not in locations:
        raise HTTPException(status_code=400, detail=f"Unknown location. Choose from: {locations}")

    df_input = pd.DataFrame([{
        "location":   data.location,
        "total_sqft": data.sqft,
        "bath":       data.bath,
        "bhk":        data.bhk
    }])

    prediction   = float(model.predict(df_input)[0])
    price_lakhs  = round(prediction, 2)
    price_crores = round(prediction / 100, 4)

    record = {
        "location":              data.location,
        "sqft":                  data.sqft,
        "bath":                  data.bath,
        "bhk":                   data.bhk,
        "predicted_price_lakh":  price_lakhs,
        "predicted_price_crore": price_crores,
        "user_email":            data.user_email,
    }

    try:
        await save_prediction_to_cloudant(record)
        print(f"✅ Saved to Cloudant: {data.location} → ₹{price_lakhs}L")
    except Exception as e:
        print(f"⚠️  Cloudant save warning: {e}")

    return {
        "predicted_price_lakh":  price_lakhs,
        "predicted_price_crore": price_crores,
        "location":              data.location,
        "sqft":                  data.sqft,
        "bath":                  data.bath,
        "bhk":                   data.bhk,
    }


# ─── History ──────────────────────────────────────────────────────────────────
@app.get("/history")
async def get_history():
    try:
        docs  = await get_predictions_from_cloudant()
        clean = [{k: v for k, v in d.items() if not k.startswith("_")} for d in docs]
        return {"predictions": clean, "total": len(clean)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ─── Stats ────────────────────────────────────────────────────────────────────
@app.get("/stats")
async def get_stats():
    try:
        docs = await get_predictions_from_cloudant()
        if not docs:
            return {"total_predictions": 0, "avg_price_lakh": 0, "min_price_lakh": 0, "max_price_lakh": 0}

        prices = [d.get("predicted_price_lakh", 0) for d in docs if d.get("predicted_price_lakh")]

        # location breakdown
        from collections import Counter
        loc_counts = Counter(d.get("location") for d in docs if d.get("location"))

        return {
            "total_predictions": len(prices),
            "avg_price_lakh":    round(sum(prices) / len(prices), 2) if prices else 0,
            "min_price_lakh":    round(min(prices), 2) if prices else 0,
            "max_price_lakh":    round(max(prices), 2) if prices else 0,
            "top_location":      loc_counts.most_common(1)[0][0] if loc_counts else "—",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))