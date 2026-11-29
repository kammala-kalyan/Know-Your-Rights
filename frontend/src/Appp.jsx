import React, { useEffect, useRef, useState } from 'react';

import { jsPDF } from 'jspdf';

// Split the model's answer into its five headings (English headings are kept in every language).
const ANSWER_HEADINGS = [
  ['situation', /situation identified/i],
  ['laws', /relevant laws?/i],
  ['info', /legal information/i],
  ['todo', /what you can do/i],
  ['notes', /important notes?/i],
];

function parseAnswer(text) {
  const out = {};
  const marks = [];
  for (const [key, re] of ANSWER_HEADINGS) {
    const m = new RegExp(String.raw`(^|\n)\s*(?:#+\s*|\*\*)?` + re.source + String.raw`\s*(?:\*\*)?\s*:?\s*(?:\*\*)?`, 'i').exec(text);
    if (m) marks.push({ key, start: m.index, end: m.index + m[0].length });
  }
  if (marks.length < 2) return out; // not in the five-part format (e.g. a refusal)
  marks.sort((a, b) => a.start - b.start);
  marks.forEach((mk, i) => {
    const body = text.slice(mk.end, i + 1 < marks.length ? marks[i + 1].start : text.length).trim();
    if (body) out[mk.key] = body;
  });
  return out;
}

import {

  AlertCircle,

  ArrowRight,

  BookOpen,

  Building,

  ChevronDown,

  ChevronRight,

  Download,

  FileText,

  Globe,

  Gavel,

  HeartHandshake,

  Info,

  Menu,

  Phone,

  Scale,

  Search,

  Shield,

  ShieldAlert,

  CheckCircle,

  X,
  Upload,

} from 'lucide-react';



const API_URL = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000/api/v1/query';
const UPLOAD_URL = import.meta.env.VITE_UPLOAD_URL || API_URL.replace(/\/query\/?$/, '/upload');

const LOGO_SRC = '/KYR logo.png';

const HERO_SRC = '/nyayDevatha.png';



const Button = ({ children, onClick, variant = 'primary', className = '', icon: Icon, disabled = false }) => {

  const base =

    'inline-flex items-center justify-center px-6 py-3 rounded-full font-medium transition-all duration-200 ease-in-out focus:outline-none focus:ring-2 focus:ring-offset-2 cursor-pointer disabled:opacity-60 disabled:cursor-not-allowed';

  const variants = {

    primary: 'bg-blue-600 text-white hover:bg-blue-700 focus:ring-blue-500 shadow-md hover:shadow-lg',

    secondary: 'bg-orange-500 text-white hover:bg-orange-600 focus:ring-orange-400 shadow-md hover:shadow-lg',

    outline: 'border-2 border-blue-600 text-blue-600 hover:bg-blue-50 focus:ring-blue-500 bg-white',

  };

  return (

    <button onClick={onClick} disabled={disabled} className={`${base} ${variants[variant]} ${className}`}>

      {Icon && <Icon className="w-5 h-5 mr-2" />}

      {children}

    </button>

  );

};



const Card = ({ children, className = '' }) => (

  <div className={`bg-white rounded-2xl shadow-sm border border-slate-100 overflow-hidden ${className}`}>{children}</div>

);



export default function App() {

  const [currentView, setCurrentView] = useState('splash');

  const [isMobileMenuOpen, setIsMobileMenuOpen] = useState(false);

  const [isSplashExiting, setIsSplashExiting] = useState(false);



  const navigateTo = (view) => {

    setCurrentView(view);

    setIsMobileMenuOpen(false);

    window.scrollTo(0, 0);

  };



  const handleEnterApp = () => {

    setIsSplashExiting(true);

    setTimeout(() => {

      setCurrentView('home');

      setIsSplashExiting(false);

      window.scrollTo(0, 0);

    }, 700);

  };



  return (

    <>

      {(currentView !== 'splash' || isSplashExiting) && (

        <div className={`min-h-screen bg-slate-50 font-sans text-slate-800 flex flex-col ${currentView === 'home' || isSplashExiting ? 'h-screen overflow-hidden' : ''}`}>

          <nav className="bg-white/95 backdrop-blur-md sticky top-0 z-50 border-b border-slate-200">

            <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">

              <div className="flex justify-between h-20 items-center">

                <div className="flex items-center cursor-pointer" onClick={() => navigateTo('home')}>

                  <img src={LOGO_SRC} alt="Know Your Rights Logo" className="w-10 h-10 rounded-full object-cover border border-blue-100 mr-3 shadow-sm" />

                  <div>

                    <span className="font-bold text-xl text-slate-900 tracking-tight block">Know Your Rights</span>

                    <span className="text-xs text-blue-600 font-medium">Legal Awareness</span>

                  </div>

                </div>

                <div className="hidden md:flex items-center space-x-8">

                  {['home', 'report', 'help', 'about'].map((item) => (

                    <button

                      key={item}

                      onClick={() => navigateTo(item)}

                      className={`text-sm font-medium transition-colors hover:text-blue-600 cursor-pointer ${currentView === item ? 'text-blue-600' : 'text-slate-600'}`}

                    >

                      {item === 'home' ? 'Home' : item === 'report' ? 'Report Situation' : item[0].toUpperCase() + item.slice(1)}

                    </button>

                  ))}

                  <div className="border-l border-slate-300 pl-8 flex items-center">

                    <Globe className="w-4 h-4 text-slate-500 mr-2" />

                    <span className="text-sm font-medium text-slate-600">EN</span>

                    <span className="text-sm font-medium text-slate-300 mx-2">|</span>

                    <span className="text-sm font-medium text-slate-400 cursor-not-allowed" title="Future scope">

                      HI

                    </span>

                  </div>

                </div>

                <button className="md:hidden text-slate-600 cursor-pointer" onClick={() => setIsMobileMenuOpen((v) => !v)}>

                  {isMobileMenuOpen ? <X className="w-6 h-6" /> : <Menu className="w-6 h-6" />}

                </button>

              </div>

            </div>

            {isMobileMenuOpen && (

              <div className="md:hidden bg-white border-b border-slate-200 px-4 pt-2 pb-4 space-y-1 shadow-lg">

                <button onClick={() => navigateTo('home')} className="block w-full text-left px-3 py-3 rounded-md text-base font-medium text-slate-700 hover:text-blue-600 hover:bg-slate-50 cursor-pointer">Home</button>

                <button onClick={() => navigateTo('report')} className="block w-full text-left px-3 py-3 rounded-md text-base font-medium text-slate-700 hover:text-blue-600 hover:bg-slate-50 cursor-pointer">Report Situation</button>

                <button onClick={() => navigateTo('help')} className="block w-full text-left px-3 py-3 rounded-md text-base font-medium text-slate-700 hover:text-blue-600 hover:bg-slate-50 cursor-pointer">Help</button>

                <button onClick={() => navigateTo('about')} className="block w-full text-left px-3 py-3 rounded-md text-base font-medium text-slate-700 hover:text-blue-600 hover:bg-slate-50 cursor-pointer">About</button>

              </div>

            )}

          </nav>



          {currentView === 'report' && (

            <div aria-hidden="true" className="fixed inset-0 z-0 pointer-events-none">

              <div className="absolute inset-0 bg-cover bg-center" style={{ backgroundImage: "url('/supreme-court-bg.webp')", filter: 'brightness(0.55) saturate(0.8)' }} />

              <div className="absolute inset-0" style={{ background: 'linear-gradient(180deg, rgba(15,23,42,0.78) 0%, rgba(23,37,84,0.62) 45%, rgba(15,23,42,0.85) 100%)' }} />

            </div>

          )}

          <main key={currentView} className={`relative z-10 max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 animate-page-in w-full flex-1 flex flex-col ${currentView === 'home' || isSplashExiting ? '' : 'py-8 md:py-12'}`}>

            {(currentView === 'home' || isSplashExiting) && <HomeView onNavigate={navigateTo} />}

            {currentView === 'report' && <ReportView onNavigate={navigateTo} isDemo={false} />}

            {currentView === 'demo' && <ReportView onNavigate={navigateTo} isDemo={true} />}

            {currentView === 'help' && <HelpView />}

            {currentView === 'about' && <AboutView />}

          </main>

          {currentView !== 'home' && !isSplashExiting && (

            <footer className="bg-slate-900 text-slate-400 py-8 mt-12">

              <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 text-center text-sm">

                <p className="mb-2">© 2026 Know Your Rights. All rights reserved.</p>

                <p>This platform provides legal awareness only and does not provide legal advice.</p>

              </div>

            </footer>

          )}

        </div>

      )}

      {currentView === 'splash' && <SplashScreen onEnter={handleEnterApp} isExiting={isSplashExiting} />}

    </>

  );

}



function SplashScreen({ onEnter, isExiting }) {

  const bgIcons = Array.from({ length: 50 }).map((_, i) => {

    const cols = 10;

    const rows = 5;

    const col = i % cols;

    const row = Math.floor(i / cols);

    const cellWidth = 100 / cols;

    const cellHeight = 100 / rows;

    const left = col * cellWidth + Math.random() * (cellWidth * 0.8);

    const top = row * cellHeight + Math.random() * (cellHeight * 0.8);

    return {

      id: i,

      Icon: [Scale, Gavel, BookOpen, Shield, Building][i % 5],

      top: `${top}%`,

      left: `${left}%`,

      delay: `${Math.random() * 5}s`,

      duration: `${Math.random() * 4 + 8}s`,

      size: Math.random() > 0.5 ? 'w-12 h-12' : 'w-8 h-8',

    };

  });



  return (

    <div

      className={`fixed inset-0 bg-gradient-to-br from-blue-900 via-blue-800 to-indigo-900 flex flex-col items-center justify-center text-white overflow-hidden transition-all duration-700 ease-in-out ${isExiting ? 'opacity-0 scale-105 pointer-events-none' : 'opacity-100 scale-100'} h-screen w-screen`}

      style={{ zIndex: 999 }}

    >

      <div className="absolute top-0 left-0 w-full h-full overflow-hidden opacity-[0.15] pointer-events-none z-0">

        {bgIcons.map((item) => (

          <item.Icon

            key={item.id}

            className={`absolute ${item.size}`}

            style={{

              top: item.top,

              left: item.left,

              animation: `floatSlow ${item.duration} ease-in-out infinite`,

              animationDelay: item.delay,

            }}

          />

        ))}

        <div className="absolute -top-20 -left-20 w-96 h-96 rounded-full bg-white blur-3xl opacity-40"></div>

        <div className="absolute bottom-10 right-10 w-64 h-64 rounded-full bg-orange-400 blur-3xl opacity-30"></div>

      </div>



      <div className="relative z-10 flex flex-col items-center w-full max-w-3xl px-6 text-center">

        <style

          dangerouslySetInnerHTML={{

            __html: `

          @keyframes softPulse {

            0%, 100% { opacity: 0.2; transform: scale(1); }

            50% { opacity: 0.4; transform: scale(1.1); }

          }

          .animate-soft-pulse { animation: softPulse 6s ease-in-out infinite; }

          @keyframes fadeUp {

            from { opacity: 0; transform: translateY(20px); }

            to { opacity: 1; transform: translateY(0); }

          }

          @keyframes fadeDown {

            from { opacity: 0; transform: translateY(-20px); }

            to { opacity: 1; transform: translateY(0); }

          }

          @keyframes fadeIn {

            from { opacity: 0; }

            to { opacity: 1; }

          }

          @keyframes floatSlow {

            0%, 100% { transform: translateY(0px); }

            50% { transform: translateY(-20px); }

          }

          .anim-fade-down { animation: fadeDown 0.6s ease-out forwards; opacity: 0; }

          .anim-fade-up { animation: fadeUp 0.6s ease-out forwards; opacity: 0; }

          .anim-fade-in { animation: fadeIn 0.6s ease-out forwards; opacity: 0; }

        `,

          }}

        />



        <div

          className="mb-8 relative flex items-center justify-center anim-fade-down"

          style={{ animationDelay: '0.1s' }}

        >

          {/* Soft Premium Glow */}

          <div className="absolute w-48 h-48 bg-blue-400/20 blur-3xl rounded-full animate-soft-pulse"></div>



          {/* Glass Circle Container */}

          <div className="relative h-40 w-40 flex items-center justify-center rounded-full border border-white/20 bg-white/10 backdrop-blur-md shadow-[0_0_40px_rgba(255,255,255,0.1)]">

            <img

              src={LOGO_SRC}

              alt="KYR Logo"

              className="w-32 h-32 object-contain drop-shadow-2xl z-10"

            />

          </div>

        </div>



        <h1 className="text-4xl md:text-6xl font-extrabold tracking-tight mb-4 anim-fade-in" style={{ animationDelay: '0.5s' }}>

          Know Your Rights

        </h1>

        <p className="text-lg md:text-2xl text-blue-200 mb-10 font-light anim-fade-in" style={{ animationDelay: '0.7s' }}>

          Situational Legal Awareness Engine

        </p>



        <div className="anim-fade-up" style={{ animationDelay: '0.9s' }}>

          <button

            onClick={onEnter}

            className="group relative inline-flex items-center justify-center px-10 py-4 text-lg font-bold text-white rounded-full bg-gradient-to-r from-orange-500 to-orange-600 hover:from-orange-400 hover:to-orange-500 shadow-[0_10px_25px_rgba(234,88,12,0.4)] transition-all duration-300 hover:-translate-y-1 focus:outline-none focus:ring-2 focus:ring-orange-400 focus:ring-offset-2 focus:ring-offset-blue-900 cursor-pointer"

          >

            Enter App

            <ArrowRight className="w-5 h-5 ml-3 transition-transform duration-300 group-hover:translate-x-1.5" />

          </button>

        </div>



        <div className="mt-10 anim-fade-in" style={{ animationDelay: '1.1s' }}>

          <p className="text-blue-200/60 text-sm md:text-base font-medium tracking-wide flex flex-wrap justify-center items-center gap-2">

            <span>Trusted Legal Information</span>

            <span className="hidden sm:inline">•</span>

            <span>Based on Indian Law</span>

            <span className="hidden sm:inline">•</span>

            <span>Public Service</span>

          </p>

        </div>

      </div>



      <div

        className="absolute bottom-8 w-full px-6 flex flex-wrap justify-center items-center gap-4 sm:gap-6 z-20 anim-fade-in"

        style={{ animationDelay: '1.3s' }}

      >

        <div className="flex items-center px-5 py-3 rounded-xl border border-white/10 bg-white/5 backdrop-blur-md shadow-lg hover:-translate-y-1 transition-transform duration-300 cursor-default">

          <ShieldAlert className="w-5 h-5 mr-3 text-orange-400 opacity-90" />

          <span className="text-blue-50 font-medium text-sm md:text-base tracking-wide">Know your rights</span>

        </div>

        <div className="flex items-center px-5 py-3 rounded-xl border border-white/10 bg-white/5 backdrop-blur-md shadow-lg hover:-translate-y-1 transition-transform duration-300 cursor-default">

          <BookOpen className="w-5 h-5 mr-3 text-orange-400 opacity-90" />

          <span className="text-blue-50 font-medium text-sm md:text-base tracking-wide">Find laws</span>

        </div>

        <div className="flex items-center px-5 py-3 rounded-xl border border-white/10 bg-white/5 backdrop-blur-md shadow-lg hover:-translate-y-1 transition-transform duration-300 cursor-default">

          <HeartHandshake className="w-5 h-5 mr-3 text-orange-400 opacity-90" />

          <span className="text-blue-50 font-medium text-sm md:text-base tracking-wide">Get help</span>

        </div>

      </div>

    </div>

  );

}



function HomeView({ onNavigate }) {

  return (

    <div className="flex flex-col lg:flex-row items-center justify-between gap-12 lg:gap-20 h-full w-full py-12">

      <div className="flex-1 text-center lg:text-left">

        <div className="inline-flex items-center px-3 py-1 rounded-full bg-blue-100 text-blue-700 text-sm font-semibold mb-6">

          <ShieldAlert className="w-4 h-4 mr-2" />

          Empowering Citizens

        </div>

        <h1 className="text-4xl md:text-5xl lg:text-6xl font-extrabold text-slate-900 leading-tight mb-6">

          Situational Legal <br className="hidden lg:block" />

          Awareness Engine

        </h1>

        <p className="text-xl md:text-2xl text-slate-600 mb-10 font-light border-l-4 border-orange-400 pl-4 ml-2 lg:ml-0">

          Explain your situation. Understand your rights. Stay aware.

        </p>

        <div className="flex flex-col sm:flex-row gap-5 w-full sm:max-w-xl mx-auto lg:mx-0">

          <Button onClick={() => onNavigate('report')} className="flex-1 py-4 text-lg font-bold shadow-xl hover:translate-y-[-2px] transition-transform" icon={FileText}>

            Report Your Situation

          </Button>

          <Button onClick={() => onNavigate('about')} variant="outline" icon={Info} className="flex-1 py-4 text-lg font-medium border-slate-200">

            Know More

          </Button>

        </div>

        <div className="mt-12 bg-white/60 backdrop-blur-sm border border-slate-200 rounded-2xl p-5 shadow-sm inline-flex items-center gap-4 animate-fade-in-up">

          <div className="w-12 h-12 rounded-full bg-blue-50 flex items-center justify-center p-2 shadow-inner">

            <img src={LOGO_SRC} alt="KYR Logo" className="w-full h-full object-contain" />

          </div>

          <div className="text-left">

            <p className="text-sm font-bold text-slate-900 tracking-tight">Trusted Legal Information</p>

            <p className="text-xs text-slate-500 font-medium">Based on verified sources and legal awareness.</p>

          </div>

        </div>

      </div>

      <div className="flex-1 w-full max-w-xl relative flex items-center justify-center">

        {/* Animated Glow Background */}

        <div className="absolute inset-0 bg-blue-400/20 rounded-full blur-[120px] animate-[pulse_6s_ease-in-out_infinite] opacity-40 scale-110 -z-10" />

        <div className="absolute inset-6 bg-orange-400/10 rounded-full blur-[100px] animate-[pulse_8s_ease-in-out_infinite] opacity-30 scale-95 -z-10" />



        <img

          src={HERO_SRC}

          alt="Nyay Devatha"

          className="w-full h-auto max-w-[280px] object-contain animate-[float_6s_ease-in-out_infinite] drop-shadow-2xl pointer-events-none"

          onError={(e) => {

            console.error('Hero Image failed to load:', HERO_SRC);

            e.currentTarget.style.display = 'none';

          }}

        />

      </div>

    </div>

  );

}



function ReportView({ onNavigate, isDemo }) {

  const [situation, setSituation] = useState('');

  const [status, setStatus] = useState('idle');

  const [result, setResult] = useState(null);

  const [error, setError] = useState('');

  const [isTipsOpen, setIsTipsOpen] = useState(false);

  const [toastMessage, setToastMessage] = useState(null);
  const [selectedFile, setSelectedFile] = useState(null);
  const [uploadStatus, setUploadStatus] = useState('idle');
  const [uploadMessage, setUploadMessage] = useState('');
  const uploadInputRef = useRef(null);

  const abortRef = useRef(null);

  const demoStartedRef = useRef(false);



  useEffect(() => () => abortRef.current?.abort(), []);



  useEffect(() => {

    let typingInterval;

    let analyzeTimeout;

    if (isDemo && !demoStartedRef.current) {

      demoStartedRef.current = true;

      const demoText =

        'I ordered a mobile phone online for Rs. 15,000, but when I opened the box, it contained a block of soap. The e-commerce company is refusing to refund my money and closed my ticket.';

      let i = 0;

      typingInterval = setInterval(() => {

        setSituation(demoText.slice(0, i + 1));

        i += 1;

        if (i >= demoText.length) {

          clearInterval(typingInterval);

          analyzeTimeout = setTimeout(() => {

            handleAnalyze(demoText);

          }, 700);

        }

      }, 28);

    }

    return () => {

      clearInterval(typingInterval);

      clearTimeout(analyzeTimeout);

    };

  }, [isDemo]);



  const handleAnalyze = async (input) => {

    // If called via button click, input is the event object.

    // If called via demo, input is the string.

    const queryText = typeof input === 'string' ? input : situation;



    if (!queryText || !queryText.trim()) return;



    setStatus('analyzing');

    setError('');

    setResult(null);



    const controller = new AbortController();

    abortRef.current = controller;



    try {

      if (isDemo && typeof input === 'string') {

        const demoResult = {

          isDemoResult: true,

          situationIdentified: "Consumer Issue – Wrong Product Delivered / Refund Refused / Possible Fraud",

          relevantLaws: [

            "Consumer Protection Act, 2019",

            "Right to Refund for Defective or Wrong Product",

            "E-commerce Rules, 2020"

          ],

          answer: "If a seller delivers a wrong or defective product and refuses refund or replacement, it may be considered an unfair trade practice under consumer protection law. E-commerce platforms are responsible for grievance redressal.",

          whatYouCanDo: [

            "File a complaint on National Consumer Helpline (1915)",

            "File complaint on consumerhelpline.gov.in",

            "Send written email to the company requesting refund",

            "Keep invoice and payment proof"

          ],

          importantNotes: [

            "Complaint should be filed within limitation period",

            "Evidence is important",

            "Consumer Court can be approached if unresolved"

          ]

        };

        setResult(demoResult);

        setStatus('result');

        return;

      }



      console.log(`Calling API: ${API_URL} with query: ${queryText}`);

      const response = await fetch(API_URL, {

        method: 'POST',

        headers: { 'Content-Type': 'application/json' },

        body: JSON.stringify({ question: queryText, top_k: 3 }),

        signal: controller.signal,

      });



      if (!response.ok) {

        const errorData = await response.json().catch(() => ({}));

        throw new Error(errorData.detail || `Backend error: ${response.status}`);

      }



      const data = await response.json();

      console.log('API Response:', data);

      setResult(data);

      setStatus('result');

    } catch (e) {

      if (e.name !== 'AbortError') {

        console.error('Analysis error:', e);

        setError(e.message || 'Failed to analyze situation');

        setStatus('idle');

      }

    }

  };

  const handleUpload = async () => {
    if (!selectedFile) return;

    setUploadStatus('uploading');
    setUploadMessage('');

    try {
      const formData = new FormData();
      formData.append('file', selectedFile);

      console.log(`Uploading document: ${selectedFile.name}`);

      const response = await fetch(UPLOAD_URL, {
        method: 'POST',
        body: formData,
      });

      const data = await response.json().catch(() => ({}));

      if (!response.ok) {
        throw new Error(data.detail || `Upload failed: ${response.status}`);
      }

      console.log('Upload response:', data);

      // Put the extracted document text into the existing
      // "Describe Your Situation" textarea so the user can review/edit it
      // and directly analyze it with the RAG system.
      if (data.extracted_text) {
        setSituation(data.extracted_text);
      }

      setUploadStatus('success');
      setUploadMessage(
        data.message ||
          `Document uploaded successfully. ${data.chunks_ingested || 0} chunks added.`
      );

      setSelectedFile(null);
      if (uploadInputRef.current) {
        uploadInputRef.current.value = '';
      }
    } catch (e) {
      console.error('Upload error:', e);
      setUploadStatus('error');
      setUploadMessage(e.message || 'Failed to upload document');
    }
  };

  if (status === 'analyzing') {

    return (

      <div className="max-w-2xl mx-auto py-20 text-center">

        <div className="inline-block relative w-20 h-20 mb-8">

          <div className="absolute inset-0 border-4 border-white/25 rounded-full" />

          <div className="absolute inset-0 border-4 border-blue-300 rounded-full border-t-transparent animate-spin" />

          <Search className="absolute inset-0 m-auto text-blue-200 w-8 h-8" />

        </div>

        <h2 className="text-2xl font-bold text-white mb-2 drop-shadow">Analyzing Situation...</h2>

        <p className="text-slate-300">Cross-referencing legal domains and available legal sources.</p>

      </div>

    );

  }



  if (status === 'result' && result) {

    const isDemoResult = result.isDemoResult;

    const displaySituation = isDemoResult ? result.situationIdentified : situation;

    const sourcesList = isDemoResult ? result.relevantLaws : (result.sources && result.sources.length > 0 ? [...new Set(result.sources.map(s => (s.act && s.section ? `${s.act} s.${s.section} (${s.source})` : (s.source || s.domain || s.title || 'Unknown Source'))))] : ['No specific sources retrieved.']);

    // The model answers under five fixed headings; split them so each goes in its own panel.
    const parsed = isDemoResult ? {} : parseAnswer(result.answer || '');

    const toItems = (text) => (text || '').split('\n').map(l => l.replace(/^\s*(?:[-*\u2022]|\d+[.)])\s*/, '').trim()).filter(l => /[\p{L}\p{N}]/u.test(l));


    const legalInfo = isDemoResult ? result.answer : (parsed.info || result.answer || 'No answer generated by model.');

    const fallbackTodo = [

      "Collect written communication and transaction proofs.",

      "Use official complaint channels relevant to this issue.",

      "Escalate to legal aid or authorities if unresolved."

    ];

    const fallbackNotes = [

      "Exact legal position depends on facts and evidence.",

      "Time limits may apply for complaints and filings.",

      "Complex cases may require professional legal advice."

    ];

    const refused = !isDemoResult && result.abstained;

    const whatYouCanDo = isDemoResult ? result.whatYouCanDo : refused ? [

      "Contact the District Legal Services Authority for free legal aid (national helpline 15100).",

      "Try describing your situation in more detail: who is involved, what happened and when."

    ] : (toItems(parsed.todo).length ? toItems(parsed.todo) : fallbackTodo);

    const importantNotes = isDemoResult ? result.importantNotes : (toItems(parsed.notes).length ? toItems(parsed.notes) : fallbackNotes);

    const citations = (!isDemoResult && !result.abstained && Array.isArray(result.citations)) ? result.citations : null;

    const invalidCitations = result.invalid_citations || [];



    const generatePDF = () => {

      const doc = new jsPDF();

      const margin = 15;

      let y = 20;



      const addText = (text, size = 12, isBold = false, isTitle = false) => {

        doc.setFontSize(size);

        doc.setFont("helvetica", isBold ? "bold" : "normal");

        if (isTitle) doc.setTextColor(25, 118, 210);

        else doc.setTextColor(40, 40, 40);



        const lines = doc.splitTextToSize(text, 180);

        for (const line of lines) {

          if (y > 280) {

            doc.addPage();

            y = 20;

          }

          doc.text(line, margin, y);

          y += size * 0.4;

        }

        y += 5; // extra spacing

      };



      addText("Know Your Rights - Legal Awareness Report", 18, true, true);

      addText(`Date: ${new Date().toLocaleDateString()}`, 10, true);

      y += 5;



      addText("Situation Identified:", 14, true, true);

      addText(displaySituation);



      addText(isDemoResult ? "Relevant Laws / Sections:" : "Sources:", 14, true, true);

      sourcesList.forEach(item => {

        let stringItem = typeof item === 'object' ? JSON.stringify(item) : item;

        addText(`• ${stringItem}`);

      });



      addText("Legal Information:", 14, true, true);

      addText(legalInfo);



      addText("What You Can Do:", 14, true, true);

      whatYouCanDo.forEach(item => addText(`• ${item}`));



      addText("Important Notes / Limitations:", 14, true, true);

      importantNotes.forEach(item => addText(`• ${item}`));



      addText("Disclaimer:", 14, true, true);

      addText("This information is for legal awareness only and not legal advice.");



      doc.save("Legal_Awareness_Report.pdf");

      setToastMessage('Report downloaded successfully!');

      setTimeout(() => setToastMessage(null), 3000);

    };



    return (

      <div className="max-w-4xl mx-auto relative animate-fade-in transition-all duration-500 ease-in-out opacity-100">

        {toastMessage && <div className="absolute top-0 right-0 bg-slate-800 text-white px-4 py-2 rounded shadow-lg z-50 animate-fade-in">{toastMessage}</div>}

        <div className="mb-8">

          <button onClick={() => { setStatus('idle'); setResult(null); setSituation(''); if (isDemo) onNavigate('report'); }} className="text-blue-200 hover:text-white flex items-center font-medium transition-colors cursor-pointer">

            <ChevronRight className="w-5 h-5 mr-1 rotate-180" /> Back to input

          </button>

        </div>

        <Card className="p-8 mb-8 border-t-4 border-blue-600 shadow-lg transition-transform duration-300">

          <div className="flex items-start justify-between mb-6 border-b border-slate-100 pb-6">

            <div>

              <h2 className="text-3xl font-bold text-slate-900 mb-2">Analysis of Your Situation</h2>

              <p className="text-slate-500">Based on the situation you described.</p>

            </div>

          </div>

          <div className="space-y-8">

            <div>

              <h3 className="text-lg font-semibold text-slate-800 mb-3 flex items-center">

                <FileText className="w-5 h-5 mr-2 text-slate-400" /> Situation Identified

              </h3>

              <div className="bg-slate-50 p-5 rounded-lg border border-slate-200">

                <p className="text-slate-700 italic">"{displaySituation}"</p>

              </div>

            </div>



            <div className={refused ? 'hidden' : ''}>

              <h3 className="text-lg font-semibold text-slate-800 mb-3 flex items-center">

                <BookOpen className="w-5 h-5 mr-2 text-blue-500" /> {isDemoResult ? 'Relevant Laws / Sections' : 'Sources'}

              </h3>

              <ul className="space-y-3">

                {sourcesList.map((law, idx) => {

                  let stringLaw = typeof law === 'object' ? JSON.stringify(law) : law;

                  return (

                    <li key={idx} className="flex items-start">

                      <span className="w-2 h-2 mt-2 mr-3 bg-blue-500 rounded-full flex-shrink-0" />

                      <p className="text-slate-700 font-medium">{stringLaw}</p>

                    </li>

                  )

                })}

              </ul>

            </div>



            <div>

              <h3 className="text-lg font-semibold text-slate-800 mb-3 flex items-center">

                <Info className="w-5 h-5 mr-2 text-indigo-500" /> Legal Information

              </h3>

              <p className="text-slate-700 bg-indigo-50 p-5 rounded-lg border border-indigo-100 leading-relaxed whitespace-pre-wrap">

                {legalInfo}

              </p>

            </div>

            {citations && invalidCitations.length > 0 && (

              <div className="bg-amber-50 border border-amber-200 text-amber-900 rounded-lg p-4 text-sm flex items-start">

                <AlertCircle className="w-5 h-5 mr-2 mt-0.5 text-amber-600 flex-shrink-0" />

                <p><span className="font-semibold">Please verify: </span>{invalidCitations.join(', ')} {invalidCitations.length === 1 ? 'was' : 'were'} cited but not found in the law sections retrieved for this answer. Check the Act text or ask a lawyer before relying on {invalidCitations.length === 1 ? 'it' : 'them'}.</p>

              </div>

            )}



            {citations && (

              <details className="text-sm border border-slate-200 rounded-lg p-4 bg-slate-50">

                <summary className="cursor-pointer text-slate-500 font-medium flex items-center">

                  <CheckCircle className="w-4 h-4 mr-2 text-emerald-600" /> Technical details: citation check

                </summary>

                <p className="text-slate-500 mt-3 mb-2">Each section cited in the answer is checked against the law that was retrieved.</p>

                {citations.length === 0 ? (

                  <p className="text-slate-500 text-sm">The answer did not cite any specific section.</p>

                ) : (

                  <ul className="flex flex-wrap gap-2">

                    {citations.map((c, idx) => {

                      const unsupported = invalidCitations.includes(c);

                      return (

                        <li key={idx} className={`px-3 py-1 rounded-full text-sm font-medium border ${unsupported ? 'bg-red-50 text-red-700 border-red-200' : 'bg-emerald-50 text-emerald-700 border-emerald-200'}`}>

                          {unsupported ? '⚠ ' : '✓ '}{c}{unsupported ? ' (not in retrieved sources — verify)' : ''}

                        </li>

                      );

                    })}

                  </ul>

                )}

              </details>

            )}

            <div>

              <h3 className="text-lg font-semibold text-slate-800 mb-3 flex items-center">

                <ShieldAlert className="w-5 h-5 mr-2 text-green-600" /> What You Can Do

              </h3>

              <ul className="space-y-3 bg-green-50 p-5 rounded-lg border border-green-100">

                {whatYouCanDo.map((item, idx) => (

                  <li key={idx} className="flex items-start"><ChevronRight className="w-5 h-5 mr-2 text-green-600 flex-shrink-0" /><p className="text-green-900">{item}</p></li>

                ))}

              </ul>

            </div>



            <div className={refused ? 'hidden' : ''}>

              <h3 className="text-lg font-semibold text-slate-800 mb-3 flex items-center">

                <AlertCircle className="w-5 h-5 mr-2 text-orange-500" /> Important Notes / Limitations

              </h3>

              <ul className="space-y-3">

                {importantNotes.map((item, idx) => (

                  <li key={idx} className="flex items-start"><span className="text-orange-500 mr-3 font-black text-xl leading-none">•</span><p className="text-slate-700">{item}</p></li>

                ))}

              </ul>

            </div>



            <div className="bg-yellow-50 border-l-4 border-yellow-400 p-4 rounded-r-lg">

              <p className="text-sm text-yellow-800 font-medium">

                <strong>Disclaimer:</strong> This information is for general legal awareness and educational purposes only. It is not legal advice.

              </p>

            </div>

          </div>

        </Card>

        <div className="flex flex-wrap gap-4 justify-center mt-10 border-t border-slate-200 pt-8 pb-10">

          <Button onClick={() => { setSituation(''); setStatus('idle'); setResult(null); if (isDemo) onNavigate('report'); }} variant="outline" icon={Search}>Analyze Another Situation</Button>

          <Button onClick={() => onNavigate('help')} variant="primary" icon={HeartHandshake}>Get Help & Resources</Button>

          <Button onClick={generatePDF} variant="secondary" icon={Download}>Download Report</Button>

        </div>

      </div>

    );

  }



  return (

    <div className="max-w-3xl mx-auto">

      {isDemo && status === 'idle' && (

        <div className="text-center mb-6 animate-fade-in">

          <span className="bg-blue-100 text-blue-800 px-4 py-2 rounded-full text-sm font-bold animate-pulse inline-block mb-2">Automated Demo in Progress...</span>

          <div>

            <button onClick={() => onNavigate('report')} className="text-sm text-slate-500 hover:text-blue-600 underline cursor-pointer">

              Skip Demo & Try Yourself

            </button>

          </div>

        </div>

      )}

      <div className="text-center mb-10">

        <h1 className="text-3xl font-bold text-white mb-4 drop-shadow">Describe Your Situation</h1>

        <p className="text-slate-200">Enter a brief description of the issue you are facing. Use simple language.</p>

      </div>

      {!isDemo && (
        <Card className="p-6 mb-6 border border-blue-100 shadow-sm">
          <div className="flex items-start gap-3">
            <div className="w-10 h-10 rounded-lg bg-blue-50 flex items-center justify-center flex-shrink-0">
              <Upload className="w-5 h-5 text-blue-600" />
            </div>
            <div>
              <h2 className="text-lg font-bold text-slate-900">Upload a Legal Document</h2>
              <p className="text-sm text-slate-500 mt-1">
                Upload a PDF or an image of a legal document. Scanned documents and images will be processed using OCR.
              </p>
            </div>
          </div>

          <div className="mt-4 flex flex-col sm:flex-row gap-3 items-stretch sm:items-center">
            <input
              ref={uploadInputRef}
              type="file"
              accept=".pdf,.docx,.txt,.md,.png,.jpg,.jpeg,application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document,text/plain,text/markdown,image/png,image/jpeg"
              onChange={(e) => {
                setSelectedFile(e.target.files?.[0] || null);
                setUploadStatus('idle');
                setUploadMessage('');
              }}
              className="flex-1 text-sm text-slate-600 border border-slate-200 rounded-lg p-2 bg-white file:mr-4 file:py-2 file:px-4 file:rounded-full file:border-0 file:bg-blue-50 file:text-blue-700 file:font-medium hover:file:bg-blue-100"
            />

            <Button
              onClick={handleUpload}
              disabled={!selectedFile || uploadStatus === 'uploading'}
              icon={Upload}
              className="px-6 whitespace-nowrap"
            >
              {uploadStatus === 'uploading' ? 'Processing...' : 'Upload & Process'}
            </Button>
          </div>

          {uploadStatus === 'uploading' && (
            <p className="mt-3 text-sm text-blue-600">
              Processing document. Scanned documents and images may take a few moments.
            </p>
          )}

          {uploadMessage && (
            <div
              className={`mt-3 rounded-lg p-3 text-sm ${
                uploadStatus === 'success'
                  ? 'bg-green-50 text-green-700 border border-green-200'
                  : 'bg-red-50 text-red-700 border border-red-200'
              }`}
            >
              {uploadMessage}
            </div>
          )}

          {uploadStatus === 'success' && (
            <p className="mt-3 text-sm text-slate-500">
              The extracted text has been placed in the situation box below.
              Review it if needed, then click <strong>Analyze Situation</strong>.
            </p>
          )}
        </Card>
      )}

      <Card className="p-2">

        <textarea

          value={situation}

          onChange={(e) => setSituation(e.target.value)}

          disabled={isDemo && status === 'idle'}

          placeholder="e.g., I bought a phone online, but they delivered a defective piece and are refusing to return it..."

          className="w-full h-48 p-4 text-lg border-0 focus:outline-none resize-none bg-transparent placeholder-slate-400 disabled:opacity-80"

        />

        <div className="bg-slate-50 p-4 border-t border-slate-100 flex justify-between items-center rounded-b-xl">

          <span className="text-sm text-slate-500 flex items-center">

            <Shield className="w-4 h-4 mr-1" /> Privacy assured

          </span>

          <Button onClick={() => handleAnalyze()} disabled={!situation.trim()} className="px-8">

            Analyze Situation

          </Button>

        </div>

      </Card>

      {error && (

        <div className="mt-4 bg-red-50 text-red-700 border border-red-200 rounded-lg p-3 text-sm flex items-center gap-2">

          <AlertCircle className="w-4 h-4" /> {error}

        </div>

      )}

      <div className="mt-8 bg-blue-50 border border-blue-100 rounded-xl overflow-hidden shadow-sm transition-all duration-300">

        <button onClick={() => setIsTipsOpen(!isTipsOpen)} className="w-full px-6 py-4 flex items-center justify-between text-left hover:bg-blue-100/50 transition-colors cursor-pointer">

          <span className="text-sm font-bold text-blue-900 flex items-center">

            <Info className="w-4 h-4 mr-2 text-blue-600" />

            Help Us Understand Your Situation

          </span>

          <ChevronDown className={`w-5 h-5 text-blue-600 transition-transform duration-300 ${isTipsOpen ? 'rotate-180' : ''}`} />

        </button>

        <div className={`px-6 transition-all duration-300 ease-in-out ${isTipsOpen ? 'max-h-96 pb-6 opacity-100' : 'max-h-0 opacity-0'}`}>

          <ul className="grid grid-cols-1 sm:grid-cols-2 gap-y-3 gap-x-6 text-sm text-slate-700 mt-2">

            <li>Describe what happened</li>

            <li>Mention people/company involved</li>

            <li>Mention money/product/service affected</li>

            <li>Mention when it happened</li>

          </ul>

        </div>

      </div>

    </div>

  );

}



function HelpView() {

  const emergencyNumbers = [

    { service: 'National Emergency Helpline', number: '112' },

    { service: 'Police', number: '100' },

    { service: 'Ambulance', number: '108' },

    { service: 'Fire', number: '101' },

    { service: 'Women Helpline', number: '1091' },

    { service: 'Cyber Crime', number: '1930' },

    { service: 'Child Helpline', number: '1098' },

    { service: 'Senior Citizen Helpline', number: '14567' },

    { service: 'Mental Health', number: '14416' },

    { service: 'Disaster Management', number: '1078' },

    { service: 'Road Accident', number: '1073' },

    { service: 'Railway', number: '139' },

    { service: 'Consumer Helpline', number: '1915' },

    { service: 'Anti-Poison', number: '1066' },

    { service: 'LPG Gas Leak', number: '1906' },

    { service: 'Electricity', number: '1912' },

  ];

  const complaints = [

    { type: 'Consumer Complaint', where: 'National Consumer Helpline' },

    { type: 'Online Fraud', where: 'cybercrime.gov.in' },

    { type: 'Women Harassment', where: 'Women Helpline / Police' },

    { type: 'Child Abuse', where: 'Childline 1098' },

    { type: 'Senior Citizen Abuse', where: 'Senior Citizen Helpline' },

    { type: 'Property Dispute', where: 'Civil Court / Legal Advisor' },

    { type: 'Police Misconduct', where: 'SP Office / Police Complaint Authority' },

    { type: 'Workplace Harassment', where: 'Internal Complaints Committee' },

    { type: 'RTI', where: 'rtionline.gov.in' },

  ];

  const websites = [

    { name: 'National Consumer Helpline', url: 'https://consumerhelpline.gov.in' },

    { name: 'Cyber Crime Reporting', url: 'https://cybercrime.gov.in' },

    { name: 'RTI Online', url: 'https://rtionline.gov.in' },

    { name: 'eCourts', url: 'https://ecourts.gov.in' },

    { name: 'National Legal Services Authority', url: 'https://nalsa.gov.in' },

    { name: 'Women & Child', url: 'https://wcd.nic.in' },

  ];

  return (

    <div className="max-w-5xl mx-auto">

      <div className="text-center mb-12">

        <h1 className="text-4xl font-bold text-slate-900 mb-4">Help & Emergency Resources</h1>

        <p className="text-xl text-red-600 bg-red-50 inline-block px-6 py-3 rounded-full font-medium border border-red-100">

          If you are in danger, contact emergency services immediately.

        </p>

      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-8 mb-12">

        <div className="lg:col-span-1">

          <Card className="border-t-4 border-red-500 shadow-md">

            <div className="bg-red-50 p-4 border-b border-red-100 flex items-center">

              <Phone className="w-6 h-6 text-red-600 mr-2" />

              <h2 className="text-xl font-bold text-red-900">Emergency Numbers</h2>

            </div>

            <ul className="divide-y divide-slate-100">

              {emergencyNumbers.map((item, idx) => (

                <li key={idx} className="flex justify-between p-4 hover:bg-slate-50 transition-colors">

                  <span className="text-slate-700 font-medium">{item.service}</span>

                  <span className="font-bold text-red-600">{item.number}</span>

                </li>

              ))}

            </ul>

          </Card>

        </div>

        <div className="lg:col-span-2 space-y-8">

          <Card className="border-t-4 border-blue-500 shadow-md">

            <div className="bg-blue-50 p-4 border-b border-blue-100 flex items-center">

              <Building className="w-6 h-6 text-blue-600 mr-2" />

              <h2 className="text-xl font-bold text-blue-900">Where to File Complaints</h2>

            </div>

            <div className="p-6 grid grid-cols-1 sm:grid-cols-2 gap-4">

              {complaints.map((item, idx) => (

                <div key={idx} className="bg-slate-50 p-4 rounded-lg border border-slate-200">

                  <p className="text-xs text-slate-500 uppercase tracking-wider mb-1 font-semibold">{item.type}</p>

                  <p className="text-slate-800 font-medium">{item.where}</p>

                </div>

              ))}

            </div>

          </Card>



          <Card className="border-t-4 border-indigo-500 shadow-md">

            <div className="bg-indigo-50 p-4 border-b border-indigo-100 flex items-center">

              <BookOpen className="w-6 h-6 text-indigo-600 mr-2" />

              <h2 className="text-xl font-bold text-indigo-900">Important Websites</h2>

            </div>

            <div className="p-4 grid grid-cols-1 sm:grid-cols-2 gap-2">

              {websites.map((site, idx) => (

                <a key={idx} href={site.url} target="_blank" rel="noopener noreferrer" className="flex items-center p-3 rounded-lg hover:bg-indigo-50 text-indigo-700 transition-colors group cursor-pointer">

                  <ChevronRight className="w-4 h-4 mr-2 text-indigo-400 group-hover:text-indigo-600" />

                  <span className="font-medium">{site.name}</span>

                </a>

              ))}

            </div>

          </Card>



          <Card className="bg-gradient-to-br from-orange-50 to-amber-50 border border-orange-200">

            <div className="p-6 flex items-start">

              <img src={LOGO_SRC} alt="KYR Logo" className="w-10 h-10 rounded-full mr-4 flex-shrink-0 mt-1" />

              <div>

                <h3 className="text-xl font-bold text-orange-900 mb-2">Free Legal Aid (India)</h3>

                <p className="text-orange-800 mb-3">Free legal aid is available for eligible citizens through the National Legal Services Authority (NALSA).</p>

                <a href="https://nalsa.gov.in" target="_blank" rel="noopener noreferrer" className="inline-flex items-center text-orange-600 font-bold hover:underline cursor-pointer">

                  Visit NALSA Website <ArrowRight className="w-4 h-4 ml-1" />

                </a>

              </div>

            </div>

          </Card>

        </div>

      </div>



      <div className="bg-yellow-100 border-l-8 border-yellow-500 p-6 rounded-r-xl shadow-sm">

        <h3 className="text-lg font-bold text-yellow-900 mb-2 flex items-center">

          <AlertCircle className="w-5 h-5 mr-2" /> Important Note

        </h3>

        <p className="text-yellow-800 leading-relaxed">

          This platform provides legal awareness only and does not provide legal advice. In serious situations, please contact the appropriate authorities, emergency services, or a qualified legal professional.

        </p>

      </div>

    </div>

  );

}



function AboutView() {

  const sections = [

    {

      title: 'Why This Platform Was Created ?',

      content:

        'Many citizens face legal and procedural issues in everyday situations such as online shopping problems, cyber fraud, workplace issues, police interaction, and property disputes. Although laws exist to protect citizens, legal information is often complex, scattered, and difficult to understand for non-legal users. As a result, people either panic, unknowingly violate rules, or fail to exercise their rights. This platform was created to provide simple, situation-based legal awareness so that citizens can understand their rights and legal boundaries in a clear and responsible manner.',

    },

    {

      title: 'What This System Does',

      content:

        'The system allows users to describe a real-life situation in simple language. The system then interprets the situation and presents commonly relevant legal provisions and explains them in simple terms so that the user can understand their rights, responsibilities, and limitations.',

    },

    {

      title: 'Important Clarification',

      content:

        'This platform does not provide legal advice, legal opinions, or case predictions. It does not replace lawyers or legal professionals. The system only provides legal awareness based on commonly known legal provisions related to everyday situations. For serious or complex legal matters, users should consult a qualified legal professional.',

      isWarning: true,

    },

    {

      title: 'Expected Impact',

      content: 'Understand rights, avoid legal mistakes, handle situations calmly, and know when to seek professional help.',

    },

    {

      title: 'Scope of the System',

      content: 'Consumer issues, cyber issues, police interaction awareness, property-related awareness, and workplace-related awareness.',

    },

    {

      title: 'Future Improvements',

      content: 'Regional languages, voice input, more legal domains, official integrations, and mobile app support.',

    },

  ];

  return (

    <div className="max-w-4xl mx-auto py-8">

      <div className="text-center mb-16">

        <h1 className="text-4xl md:text-5xl font-extrabold text-slate-900 mb-6 tracking-tight">About Know Your Rights</h1>

        <div className="bg-blue-600 text-white text-lg md:text-xl font-medium py-4 px-8 rounded-full shadow-lg inline-block">

          This platform converts real-life situations into understandable legal awareness to help citizens know their rights and legal boundaries.

        </div>

      </div>

      <div className="space-y-12">

        {sections.map((section, idx) => (

          <div key={idx} className="relative pl-8 md:pl-0">

            <div className="hidden md:block absolute left-8 top-10 bottom-[-3rem] w-px bg-slate-200 last:hidden" />

            <div className="md:flex md:gap-8 items-start relative">

              <div className="absolute left-[-2.5rem] md:static w-16 flex justify-center flex-shrink-0 mt-1">

                <div className={`w-8 h-8 rounded-full flex items-center justify-center border-4 border-white shadow-sm z-10 ${section.isWarning ? 'bg-red-500' : 'bg-blue-600'}`}>

                  {section.isWarning ? <AlertCircle className="w-4 h-4 text-white" /> : <Info className="w-4 h-4 text-white" />}

                </div>

              </div>

              <div className="flex-1">

                <h2 className={`text-2xl font-bold mb-4 ${section.isWarning ? 'text-red-700' : 'text-slate-800'}`}>{section.title}</h2>

                <Card className={`p-6 md:p-8 ${section.isWarning ? 'bg-red-50 border-red-200' : 'bg-white'}`}>

                  <div className={`text-lg leading-relaxed ${section.isWarning ? 'text-red-900 font-medium' : 'text-slate-600'}`}>

                    {section.content}

                  </div>

                </Card>

              </div>

            </div>

          </div>

        ))}

      </div>

    </div>

  );

}
