# BilingualSense AI - Streamlit Deployment Guide

## 🚀 Deploy to Streamlit Community Cloud

### Prerequisites
- ✅ GitHub repository (already done!)
- ✅ Streamlit Community Cloud account (free)
- ✅ All code pushed to main branch (already done!)

---

## Step-by-Step Deployment

### 1. Create Streamlit Community Cloud Account

1. Go to **https://streamlit.io/cloud**
2. Click **"Sign up"** or **"Get started"**
3. Sign in with your **GitHub account**
4. Authorize Streamlit to access your repositories

### 2. Deploy Your App

#### Option A: From Streamlit Cloud Dashboard

1. Go to **https://share.streamlit.io/**
2. Click **"New app"** button
3. Fill in the deployment form:
   - **Repository**: `ShahwarYasir/BilingualSense-AI`
   - **Branch**: `main`
   - **Main file path**: `app/streamlit_app.py`
   - **App URL** (optional): Choose a custom URL like `bilingualsense-ai`

4. Click **"Deploy!"**

#### Option B: Direct URL Method

Visit this URL and it will auto-detect your repo:
```
https://share.streamlit.io/deploy?repository=ShahwarYasir/BilingualSense-AI&branch=main&mainModule=app/streamlit_app.py
```

### 3. Configure Advanced Settings (Optional)

Click **"Advanced settings"** before deploying:

- **Python version**: `3.9` or `3.10` (recommended for Streamlit Cloud)
- **Environment variables**: None needed for this app
- **Secrets**: None needed for this app

### 4. Wait for Deployment

- Initial deployment takes **3-5 minutes**
- Streamlit will:
  - Clone your repository
  - Install dependencies from `requirements.txt`
  - Start your app
  - Provide a public URL

### 5. Access Your App

Once deployed, you'll get a URL like:
```
https://bilingualsense-ai.streamlit.app
```
or
```
https://shahwaryasir-bilingualsense-ai-appstreamlit-app-xyz123.streamlit.app
```

---

## 📋 Pre-Deployment Checklist

### ✅ Required Files (Already in Repo)

- [x] `app/streamlit_app.py` - Main app entry point
- [x] `requirements.txt` - Python dependencies
- [x] `.streamlit/config.toml` - Theme configuration
- [x] `app/components/*.py` - All page components
- [x] `app/theme.py` - CSS theme
- [x] `artifacts/` - Model files (BiLSTM, vocab)
- [x] `data/splits/` - Dataset metadata
- [x] `reports/` - Metrics and visualizations

### ✅ Dependencies Check

Your `requirements.txt` includes:
```
pandas>=2.0
numpy>=1.24
scikit-learn>=1.3
datasets>=2.18
pyarrow
joblib
matplotlib
torch
streamlit
pytest
```

**Note**: PyTorch may take longer to install (adds ~2 minutes to deployment time)

---

## 🔧 Troubleshooting

### Issue: "App is taking too long to load"

**Cause**: Large model files or dependencies  
**Solution**: This is normal for first deployment. PyTorch installation takes time.

### Issue: "Module not found" errors

**Cause**: Missing dependency in requirements.txt  
**Solution**: 
```bash
# Add missing package to requirements.txt
echo "package-name" >> requirements.txt
git add requirements.txt
git commit -m "fix: add missing dependency"
git push origin main
```

The app will auto-redeploy on push to main.

### Issue: "File not found" for assets

**Cause**: Assets not committed to git  
**Solution**: 
```bash
git add app/assets/
git commit -m "feat: add UI assets"
git push origin main
```

### Issue: Memory limit exceeded

**Cause**: Streamlit Cloud free tier has 1GB RAM limit  
**Solution**: 
- Optimize model loading (lazy load models)
- Use caching with `@st.cache_resource`
- Consider upgrading to Streamlit Cloud Pro ($20/month)

### Issue: App crashes on startup

**Check logs**:
1. Go to Streamlit Cloud dashboard
2. Click on your app
3. Click "Manage app" → "Logs"
4. Check for error messages

---

## 🔄 Auto-Deployment

Streamlit Cloud automatically redeploys when you push to your repository:

```bash
# Make changes locally
git add .
git commit -m "feat: update UI"
git push origin main

# App will automatically redeploy in ~2-3 minutes
```

### Disable Auto-Deploy (Optional)

1. Go to app settings on Streamlit Cloud
2. Turn off "Auto-deploy"
3. Manually trigger deploys with "Reboot app" button

---

## 📊 Monitoring Your App

### View Analytics

1. Go to **Streamlit Cloud dashboard**
2. Select your app
3. View:
   - **Daily active users**
   - **Requests per day**
   - **Resource usage** (CPU, RAM)

### View Logs

```
Manage app → Logs
```

Shows:
- Startup logs
- Runtime errors
- User interactions
- Model predictions

---

## 🎯 Optimize for Production

### 1. Add Caching to Speed Up Loading

The app already uses caching, but verify:

```python
@st.cache_resource
def load_model(model_name):
    # Model loading code
    return model
```

### 2. Add Loading Indicators

Already implemented in `app/components/loader.py`

### 3. Add Error Handling

Already implemented with try-except blocks in all components

### 4. Monitor Performance

Use Streamlit Cloud metrics to track:
- Load time
- Memory usage
- User engagement

---

## 💰 Streamlit Cloud Pricing

### Free Tier (Community Cloud)
- ✅ **1 public app**
- ✅ **1 GB RAM**
- ✅ **1 CPU core**
- ✅ Unlimited users
- ✅ Auto-deploy on git push
- ✅ HTTPS/SSL included

**Perfect for BilingualSense AI!**

### Pro Tier ($20/month per user)
- Unlimited apps
- Private apps
- 2 GB RAM
- Priority support
- Custom domains

---

## 🔐 Security Notes

### Public App
- Your code is **public** (GitHub repo is public)
- Your app is **publicly accessible**
- No authentication required to use it

### Private App (Pro only)
- Restrict access with email whitelist
- Password protection
- SSO integration

---

## 🌐 Custom Domain (Optional)

### Free Tier
You get: `yourapp.streamlit.app`

### Pro Tier
You can use: `www.yourdomain.com`

Steps:
1. Upgrade to Streamlit Cloud Pro
2. Go to app settings
3. Add custom domain
4. Update DNS records (CNAME)

---

## 📱 Mobile Responsiveness

Your app is already mobile-responsive thanks to:
- CSS Grid with breakpoints
- `st.columns()` that stack on mobile
- Responsive card layouts

Test on mobile after deployment!

---

## 🎨 Sharing Your App

After deployment, share your app:

### Social Media
```
🎉 Check out BilingualSense AI - sentiment analysis for English & Roman Urdu!
🔗 https://bilingualsense-ai.streamlit.app
📊 Three ML models | 🎯 Real-time predictions | 🎨 Beautiful dashboard
```

### README Badge

Add to your GitHub README:
```markdown
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://your-app-url.streamlit.app)
```

### Embed in Website

Streamlit provides an embed code:
```html
<iframe src="https://your-app-url.streamlit.app?embedded=true" width="100%" height="800"></iframe>
```

---

## 📞 Support

### Streamlit Community Forum
https://discuss.streamlit.io/

### Streamlit Documentation
https://docs.streamlit.io/streamlit-community-cloud

### GitHub Issues
Report bugs in your repo: https://github.com/ShahwarYasir/BilingualSense-AI/issues

---

## 🚀 Quick Deploy Checklist

- [ ] Sign up for Streamlit Community Cloud
- [ ] Connect GitHub account
- [ ] Click "New app"
- [ ] Select `ShahwarYasir/BilingualSense-AI`
- [ ] Set main file: `app/streamlit_app.py`
- [ ] Click "Deploy!"
- [ ] Wait 3-5 minutes
- [ ] Share your app URL!

---

## 📸 Expected Result

After deployment, your app will show:
- 🏠 **Home**: Wine/pink/teal dashboard with cover image
- 🔍 **Analyzer**: Real-time sentiment prediction
- 📊 **Metrics**: Model performance comparison
- ℹ️ **About**: Project details and limitations

**Fully functional, beautiful, and production-ready!** ✨

---

## Next Steps After Deployment

1. **Test all features** on the live app
2. **Share the URL** with your team/professor
3. **Monitor usage** via Streamlit Cloud dashboard
4. **Collect feedback** from users
5. **Iterate and improve** based on analytics

---

**Your BilingualSense AI app is ready to deploy!** 🎉

Need help? Open an issue on GitHub or ask in Streamlit's community forum.
