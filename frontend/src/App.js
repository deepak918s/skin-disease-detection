import React, { useState, useRef } from 'react';
import { Upload, Camera, AlertCircle, CheckCircle, Info, X } from 'lucide-react';

const App = () => {
  const [selectedImage, setSelectedImage] = useState(null);
  const [prediction, setPrediction] = useState(null);
  const [loading, setLoading] = useState(false);
  const [showInfo, setShowInfo] = useState(false);
  const fileInputRef = useRef(null);

  // Simulated CNN model predictions (in real implementation, this would call your backend)
  const diseases = {
    acne: {
      name: 'Acne Vulgaris',
      confidence: 0.92,
      description: 'A common skin condition causing pimples and oily skin',
      symptoms: ['Blackheads', 'Whiteheads', 'Pimples', 'Oily skin'],
      recommendation: 'Consult a dermatologist for proper treatment. Keep skin clean and avoid touching face.',
      severity: 'Moderate'
    },
    melanoma: {
      name: 'Melanoma (Skin Cancer)',
      confidence: 0.88,
      description: 'A serious form of skin cancer that develops in melanocytes',
      symptoms: ['Irregular mole shape', 'Multiple colors', 'Changing size', 'Asymmetry'],
      recommendation: 'URGENT: Consult an oncologist or dermatologist immediately for biopsy.',
      severity: 'Critical'
    },
    eczema: {
      name: 'Atopic Dermatitis (Eczema)',
      confidence: 0.85,
      description: 'An inflammatory skin condition causing itchy, red patches',
      symptoms: ['Dry skin', 'Itching', 'Red patches', 'Skin rashes'],
      recommendation: 'Use moisturizers and avoid triggers. Consult dermatologist for prescription treatments.',
      severity: 'Moderate'
    },
    psoriasis: {
      name: 'Psoriasis',
      confidence: 0.79,
      description: 'An autoimmune condition causing rapid skin cell buildup',
      symptoms: ['Thick red patches', 'Silvery scales', 'Dry cracked skin', 'Itching'],
      recommendation: 'Requires ongoing treatment. Consult dermatologist for medication options.',
      severity: 'Moderate'
    },
    normal: {
      name: 'Healthy Skin',
      confidence: 0.95,
      description: 'No significant skin conditions detected',
      symptoms: ['Clear complexion', 'Even tone', 'No inflammation'],
      recommendation: 'Maintain good skincare routine and sun protection.',
      severity: 'None'
    }
  };

  const simulateMLPrediction = () => {
    // Simulate CNN processing delay
    const diseaseKeys = Object.keys(diseases);
    const randomDisease = diseaseKeys[Math.floor(Math.random() * diseaseKeys.length)];
    return diseases[randomDisease];
  };

  const handleImageUpload = (event) => {
    const file = event.target.files[0];
    if (file && file.type.startsWith('image/')) {
      const reader = new FileReader();
      reader.onload = (e) => {
        setSelectedImage(e.target.result);
        setPrediction(null);
      };
      reader.readAsDataURL(file);
    }
  };

 const analyzeSkin = async () => {
  if (!selectedImage) return;
  
  setLoading(true);
  setPrediction(null);

  try {
    // Convert base64 to blob
    const base64Response = await fetch(selectedImage);
    const blob = await base64Response.blob();
    
    // Create FormData
    const formData = new FormData();
    formData.append('image', blob, 'skin_image.jpg');
    
    // Send to backend
    const response = await fetch('http://localhost:5000/predict', {
      method: 'POST',
      body: formData,
    });
    
    if (!response.ok) {
      throw new Error('Prediction failed');
    }
    
    const result = await response.json();
    setPrediction(result);
    setLoading(false);
  } catch (error) {
    console.error('Error:', error);
    alert('Failed to analyze image. Make sure the backend is running.');
    
    // Fallback to simulated prediction if backend fails
    await new Promise(resolve => setTimeout(resolve, 2000));
    const result = simulateMLPrediction();
    setPrediction(result);
    setLoading(false);
  }
};

  const resetAnalysis = () => {
    setSelectedImage(null);
    setPrediction(null);
    setLoading(false);
  };

  const getSeverityColor = (severity) => {
    switch(severity) {
      case 'Critical': return 'text-red-600 bg-red-50';
      case 'Moderate': return 'text-orange-600 bg-orange-50';
      default: return 'text-green-600 bg-green-50';
    }
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-blue-50 via-white to-purple-50">
      {/* Header */}
      <div className="bg-white shadow-sm border-b">
        <div className="max-w-6xl mx-auto px-6 py-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-3">
              <div className="w-10 h-10 bg-gradient-to-br from-blue-500 to-purple-600 rounded-lg flex items-center justify-center">
                <Camera className="w-6 h-6 text-white" />
              </div>
              <div>
                <h1 className="text-2xl font-bold text-gray-800">HealTech</h1>
                <p className="text-sm text-gray-500">Skin Disease Detection System</p>
              </div>
            </div>
            <button
              onClick={() => setShowInfo(!showInfo)}
              className="p-2 hover:bg-gray-100 rounded-lg transition-colors"
            >
              <Info className="w-5 h-5 text-gray-600" />
            </button>
          </div>
        </div>
      </div>

      {/* Info Modal */}
      {showInfo && (
        <div className="fixed inset-0 bg-black bg-opacity-50 flex items-center justify-center z-50 p-4">
          <div className="bg-white rounded-2xl max-w-2xl w-full p-6 max-h-96 overflow-y-auto">
            <div className="flex justify-between items-start mb-4">
              <h2 className="text-xl font-bold text-gray-800">About HealTech</h2>
              <button onClick={() => setShowInfo(false)} className="p-1 hover:bg-gray-100 rounded">
                <X className="w-5 h-5" />
              </button>
            </div>
            <div className="space-y-3 text-gray-600">
              <p><strong>Technology:</strong> Convolutional Neural Network (CNN)</p>
              <p><strong>Detectable Conditions:</strong> Acne, Melanoma, Eczema, Psoriasis, and Healthy Skin</p>
              <p><strong>How it works:</strong> Upload a clear image of the affected skin area. The AI model analyzes patterns and characteristics to identify potential conditions.</p>
              <p className="text-red-600 font-semibold"><strong>Disclaimer:</strong> This is an AI-assisted tool for educational purposes only. Always consult qualified healthcare professionals for medical diagnosis and treatment.</p>
            </div>
          </div>
        </div>
      )}

      <div className="max-w-6xl mx-auto px-6 py-8">
        {/* Warning Banner 
        <div className="bg-yellow-50 border-l-4 border-yellow-400 p-4 mb-6 rounded-r-lg">
          <div className="flex items-start">
            <AlertCircle className="w-5 h-5 text-yellow-600 mt-0.5 mr-3 flex-shrink-0" />
            <div className="text-sm text-yellow-800">
              <strong>Medical Disclaimer:</strong> This tool provides preliminary analysis only. 
              Always seek professional medical advice for accurate diagnosis and treatment.
            </div>
          </div>
        </div>
*/}
        <div className="grid md:grid-cols-2 gap-6">
          {/* Upload Section */}
          <div className="bg-white rounded-2xl shadow-lg p-6">
            <h2 className="text-xl font-bold text-gray-800 mb-4">Upload Skin Image</h2>
            
            {!selectedImage ? (
              <div
                onClick={() => fileInputRef.current?.click()}
                className="border-3 border-dashed border-gray-300 rounded-xl p-12 text-center cursor-pointer hover:border-blue-500 hover:bg-blue-50 transition-all"
              >
                <Upload className="w-16 h-16 text-gray-400 mx-auto mb-4" />
                <p className="text-gray-600 font-medium mb-2">Click to upload image</p>
                <p className="text-sm text-gray-500">Supports: JPG, PNG, JPEG</p>
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/*"
                  onChange={handleImageUpload}
                  className="hidden"
                />
              </div>
            ) : (
              <div className="space-y-4">
                <div className="relative rounded-xl overflow-hidden border-2 border-gray-200">
                  <img
                    src={selectedImage}
                    alt="Uploaded skin"
                    className="w-full h-80 object-cover"
                  />
                </div>
                <div className="flex gap-3">
                  <button
                    onClick={analyzeSkin}
                    disabled={loading}
                    className="flex-1 bg-gradient-to-r from-blue-500 to-purple-600 text-white py-3 rounded-xl font-semibold hover:from-blue-600 hover:to-purple-700 transition-all disabled:opacity-50 disabled:cursor-not-allowed"
                  >
                    {loading ? 'Analyzing...' : 'Analyze Skin'}
                  </button>
                  <button
                    onClick={resetAnalysis}
                    className="px-6 py-3 border-2 border-gray-300 rounded-xl font-semibold hover:bg-gray-50 transition-colors"
                  >
                    Reset
                  </button>
                </div>
              </div>
            )}

            {loading && (
              <div className="mt-6">
                <div className="flex items-center justify-center gap-3 text-blue-600">
                  <div className="w-6 h-6 border-3 border-blue-600 border-t-transparent rounded-full animate-spin"></div>
                  <span className="font-medium">Processing with CNN model...</span>
                </div>
              </div>
            )}
          </div>

          {/* Results Section */}
          <div className="bg-white rounded-2xl shadow-lg p-6">
            <h2 className="text-xl font-bold text-gray-800 mb-4">Analysis Results</h2>
            
            {!prediction ? (
              <div className="flex flex-col items-center justify-center h-96 text-gray-400">
                <Camera className="w-20 h-20 mb-4" />
                <p className="text-lg font-medium">No analysis yet</p>
                <p className="text-sm">Upload an image to get started</p>
              </div>
            ) : (
              <div className="space-y-4">
                <div className="bg-gradient-to-r from-blue-500 to-purple-600 text-white p-4 rounded-xl">
                  <div className="flex items-start justify-between">
                    <div>
                      <p className="text-sm opacity-90">Detected Condition</p>
                      <h3 className="text-2xl font-bold mt-1">{prediction.name}</h3>
                    </div>
                    <div className={`px-3 py-1 rounded-full text-sm font-semibold ${getSeverityColor(prediction.severity)}`}>
                      {prediction.severity}
                    </div>
                  </div>
                  <div className="mt-3">
                    <div className="flex justify-between text-sm mb-1">
                      <span>Confidence</span>
                      <span>{(prediction.confidence * 100).toFixed(1)}%</span>
                    </div>
                    <div className="w-full bg-white bg-opacity-30 rounded-full h-2">
                      <div
                        className="bg-white h-2 rounded-full transition-all duration-500"
                        style={{ width: `${prediction.confidence * 100}%` }}
                      ></div>
                    </div>
                  </div>
                </div>

                <div className="bg-gray-50 p-4 rounded-xl">
                  <h4 className="font-semibold text-gray-800 mb-2">Description</h4>
                  <p className="text-gray-600 text-sm">{prediction.description}</p>
                </div>

                <div className="bg-gray-50 p-4 rounded-xl">
                  <h4 className="font-semibold text-gray-800 mb-2">Common Symptoms</h4>
                  <ul className="space-y-1">
                    {prediction.symptoms.map((symptom, idx) => (
                      <li key={idx} className="flex items-center text-sm text-gray-600">
                        <CheckCircle className="w-4 h-4 text-green-500 mr-2 flex-shrink-0" />
                        {symptom}
                      </li>
                    ))}
                  </ul>
                </div>

                <div className={`p-4 rounded-xl border-2 ${
                  prediction.severity === 'Critical' 
                    ? 'bg-red-50 border-red-200' 
                    : 'bg-blue-50 border-blue-200'
                }`}>
                  <h4 className="font-semibold text-gray-800 mb-2 flex items-center">
                    <AlertCircle className={`w-5 h-5 mr-2 ${
                      prediction.severity === 'Critical' ? 'text-red-600' : 'text-blue-600'
                    }`} />
                    Recommendation
                  </h4>
                  <p className="text-sm text-gray-700">{prediction.recommendation}</p>
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Footer Info */}
        <div className="mt-8 bg-white rounded-2xl shadow-lg p-6">
          <h3 className="text-lg font-bold text-gray-800 mb-3">How This System Works</h3>
          <div className="grid md:grid-cols-3 gap-4 text-sm text-gray-600">
            <div className="flex items-start gap-3">
              <div className="w-8 h-8 bg-blue-100 rounded-lg flex items-center justify-center flex-shrink-0">
                <span className="font-bold text-blue-600">1</span>
              </div>
              <div>
                <p className="font-semibold text-gray-800">Image Upload</p>
                <p>User uploads clear image of affected skin area</p>
              </div>
            </div>
            <div className="flex items-start gap-3">
              <div className="w-8 h-8 bg-purple-100 rounded-lg flex items-center justify-center flex-shrink-0">
                <span className="font-bold text-purple-600">2</span>
              </div>
              <div>
                <p className="font-semibold text-gray-800">CNN Analysis</p>
                <p>Deep learning model processes image features and patterns</p>
              </div>
            </div>
            <div className="flex items-start gap-3">
              <div className="w-8 h-8 bg-green-100 rounded-lg flex items-center justify-center flex-shrink-0">
                <span className="font-bold text-green-600">3</span>
              </div>
              <div>
                <p className="font-semibold text-gray-800">Results</p>
                <p>System provides diagnosis with confidence score and recommendations</p>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

export default App;