import { useState } from 'react';
import axios from 'axios';
import { UploadCloud, Shield, ShieldAlert, CheckCircle, Fingerprint, Activity, Image as ImageIcon } from 'lucide-react';
import './index.css';

const API_BASE = 'http://localhost:8000/api';

function App() {
  const [activeTab, setActiveTab] = useState('scan'); // 'scan' or 'register'
  
  // Registration State
  const [regFile, setRegFile] = useState(null);
  const [userId, setUserId] = useState('USER_001');
  const [regStatus, setRegStatus] = useState('');

  // Scan State
  const [scanFile, setScanFile] = useState(null);
  const [scanResult, setScanResult] = useState(null);
  const [isScanning, setIsScanning] = useState(false);

  // Handlers
  const handleRegister = async (e) => {
    e.preventDefault();
    if (!regFile || !userId) return;

    setRegStatus('Registering...');
    const formData = new FormData();
    formData.append('file', regFile);

    try {
      const res = await axios.post(`${API_BASE}/register?user_id=${userId}`, formData);
      setRegStatus('✅ ' + res.data.message);
    } catch (err) {
      setRegStatus('❌ Registration failed: ' + (err.response?.data?.detail || err.message));
    }
  };

  const handleScan = async (e) => {
    e.preventDefault();
    if (!scanFile) return;

    setIsScanning(true);
    setScanResult(null);

    const formData = new FormData();
    formData.append('file', scanFile);

    try {
      const res = await axios.post(`${API_BASE}/scan`, formData);
      setScanResult(res.data);
    } catch (err) {
      setScanResult({
        action: 'ERROR',
        reason: 'Failed to scan image: ' + (err.response?.data?.detail || err.message)
      });
    } finally {
      setIsScanning(false);
    }
  };

  return (
    <>
      <nav className="navbar">
        <div className="logo">
          <Shield size={28} color="#60a5fa" />
          NARI-SHIELD
        </div>
        <div style={{ display: 'flex', gap: '20px' }}>
          <button 
            className={`btn ${activeTab === 'scan' ? 'btn-primary' : ''}`}
            style={activeTab !== 'scan' ? { background: 'transparent', color: 'var(--text-muted)' } : {}}
            onClick={() => setActiveTab('scan')}
          >
            <Activity size={18} /> Scanner
          </button>
          <button 
            className={`btn ${activeTab === 'register' ? 'btn-primary' : ''}`}
            style={activeTab !== 'register' ? { background: 'transparent', color: 'var(--text-muted)' } : {}}
            onClick={() => setActiveTab('register')}
          >
            <Fingerprint size={18} /> Register DB
          </button>
        </div>
      </nav>

      <main style={{ padding: '60px 20px', maxWidth: '800px', margin: '0 auto', width: '100%' }}>
        
        {/* --- SCANNER VIEW --- */}
        {activeTab === 'scan' && (
          <div className="glass-panel animate-fade-in" style={{ padding: '40px' }}>
            <div style={{ textAlign: 'center', marginBottom: '40px' }}>
              <h1 style={{ fontSize: '2.5rem', marginBottom: '16px' }}>Proactive Defense Scanner</h1>
              <p style={{ color: 'var(--text-muted)', fontSize: '1.1rem' }}>
                Upload an image. The system will extract faces, check if they belong to a protected identity, and block AI-generated deepfakes.
              </p>
            </div>

            <form onSubmit={handleScan}>
              <label className="dropzone" style={{ display: 'block' }}>
                <UploadCloud size={48} className="dropzone-icon" />
                <h3 style={{ marginBottom: '8px' }}>Drag & drop media or click to upload</h3>
                <p style={{ color: 'var(--text-muted)' }}>Supports JPG, PNG, MP4</p>
                <input 
                  type="file" 
                  style={{ display: 'none' }} 
                  accept="image/*,video/*"
                  onChange={(e) => setScanFile(e.target.files[0])}
                />
              </label>

              {scanFile && (
                <div style={{ marginTop: '20px', display: 'flex', alignItems: 'center', gap: '12px', background: 'rgba(0,0,0,0.3)', padding: '12px', borderRadius: '8px' }}>
                  <ImageIcon size={20} color="var(--primary)" />
                  <span>{scanFile.name}</span>
                </div>
              )}

              <button 
                type="submit" 
                className="btn btn-primary" 
                style={{ width: '100%', marginTop: '24px', padding: '16px', fontSize: '1.1rem' }}
                disabled={!scanFile || isScanning}
              >
                {isScanning ? (
                  <>
                    <Activity size={20} className="spin" /> Scanning Upload...
                  </>
                ) : (
                  <>
                    <ShieldAlert size={20} /> Analyze Upload
                  </>
                )}
              </button>
            </form>

            {/* Scan Results */}
            {scanResult && (
              <div className={`result-card animate-fade-in ${scanResult.action === 'BLOCK' ? 'result-block' : 'result-allow'}`}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '12px', marginBottom: '8px' }}>
                  {scanResult.action === 'BLOCK' ? <ShieldAlert size={28} color="var(--danger)" /> : <CheckCircle size={28} color="var(--success)" />}
                  <h2 style={{ fontSize: '1.8rem' }}>
                    {scanResult.action === 'BLOCK' ? 'UPLOAD BLOCKED' : 'UPLOAD ALLOWED'}
                  </h2>
                </div>
                <p style={{ fontSize: '1.1rem', lineHeight: '1.6' }}>{scanResult.reason}</p>
                
                {scanResult.matched_id && (
                  <div style={{ marginTop: '16px', paddingTop: '16px', borderTop: '1px solid var(--border-color)', display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '16px' }}>
                    <div>
                      <p style={{ color: 'var(--text-muted)', fontSize: '0.9rem', marginBottom: '4px' }}>Identity Matched</p>
                      <p style={{ fontWeight: 'bold' }}>{scanResult.matched_id} ({(scanResult.similarity * 100).toFixed(1)}%)</p>
                    </div>
                    {scanResult.fake_probability !== null && (
                      <div>
                        <p style={{ color: 'var(--text-muted)', fontSize: '0.9rem', marginBottom: '4px' }}>AI Forgery Probability</p>
                        <p style={{ fontWeight: 'bold', color: scanResult.is_fake ? 'var(--danger)' : 'var(--success)' }}>
                          {(scanResult.fake_probability * 100).toFixed(1)}%
                        </p>
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        {/* --- REGISTER VIEW --- */}
        {activeTab === 'register' && (
          <div className="glass-panel animate-fade-in" style={{ padding: '40px' }}>
            <div style={{ textAlign: 'center', marginBottom: '40px' }}>
              <h1 style={{ fontSize: '2.5rem', marginBottom: '16px' }}>Identity Registration</h1>
              <p style={{ color: 'var(--text-muted)', fontSize: '1.1rem' }}>
                Add authorized photos to the FAISS Database to protect this user from deepfake impersonation.
              </p>
            </div>

            <form onSubmit={handleRegister}>
              <div style={{ marginBottom: '24px' }}>
                <label style={{ display: 'block', marginBottom: '8px', fontWeight: 'bold' }}>User ID</label>
                <input 
                  type="text" 
                  value={userId}
                  onChange={(e) => setUserId(e.target.value)}
                  style={{ width: '100%', padding: '12px', borderRadius: '8px', border: '1px solid var(--border-color)', background: 'rgba(0,0,0,0.2)', color: 'white', fontSize: '1rem' }}
                />
              </div>

              <label className="dropzone" style={{ display: 'block' }}>
                <Fingerprint size={48} className="dropzone-icon" />
                <h3 style={{ marginBottom: '8px' }}>Select baseline photo</h3>
                <input 
                  type="file" 
                  style={{ display: 'none' }} 
                  accept="image/*"
                  onChange={(e) => setRegFile(e.target.files[0])}
                />
              </label>

              {regFile && (
                <div style={{ marginTop: '20px', padding: '12px', background: 'rgba(0,0,0,0.3)', borderRadius: '8px' }}>
                  Selected: {regFile.name}
                </div>
              )}

              <button 
                type="submit" 
                className="btn btn-primary" 
                style={{ width: '100%', marginTop: '24px', padding: '16px', fontSize: '1.1rem' }}
                disabled={!regFile}
              >
                Register into FAISS
              </button>

              {regStatus && (
                <div style={{ marginTop: '24px', textAlign: 'center', fontWeight: 'bold', color: regStatus.startsWith('✅') ? 'var(--success)' : 'var(--danger)' }}>
                  {regStatus}
                </div>
              )}
            </form>
          </div>
        )}

      </main>
    </>
  );
}

export default App;
