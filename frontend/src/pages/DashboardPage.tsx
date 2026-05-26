import React, { useEffect, useState } from 'react';
import {
  BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer,
  PieChart, Pie, Cell, LineChart, Line, CartesianGrid, Legend,
  RadarChart, Radar, PolarGrid, PolarAngleAxis, PolarRadiusAxis,
} from 'recharts';
import { analyticsAPI } from '../services/api';
import toast from 'react-hot-toast';

interface DashboardData {
  summary: {
    total_predictions: number;
    total_images: number;
    predictions_last_30d: number;
    predictions_last_7d: number;
    avg_gender_confidence: number;
    avg_age_confidence: number;
    avg_processing_time_ms: number;
  };
  gender_distribution: { male: number; female: number };
  age_distribution: { group: string; count: number }[];
  daily_evolution: {
    date: string;
    total_predictions: number;
    male_count: number;
    female_count: number;
  }[];
}

const GENDER_COLORS  = ['#378ADD', '#D4537E'];
const AGE_COLORS     = ['#1D9E75','#534AB7','#BA7517','#E24B4A','#378ADD','#D4537E','#0F6E56'];

function StatCard({ icon, label, value, sub, color, trend }: any) {
  return (
    <div className="card" style={{ padding: '18px 20px' }}>
      <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
          <div style={{
            width: 42, height: 42, borderRadius: 12, flexShrink: 0,
            background: color + '18',
            display: 'flex', alignItems: 'center', justifyContent: 'center', fontSize: 20,
          }}>{icon}</div>
          <div>
            <div style={{ fontSize: 11, color: '#9CA3AF', fontWeight: 500, textTransform: 'uppercase', letterSpacing: '0.5px' }}>
              {label}
            </div>
            <div style={{ fontSize: 24, fontWeight: 700, color: '#0F172A', lineHeight: 1.2, marginTop: 2 }}>
              {value}
            </div>
          </div>
        </div>
        {trend && (
          <span style={{
            fontSize: 11, fontWeight: 600, padding: '3px 8px',
            borderRadius: 20, background: '#E1F5EE', color: '#0F6E56',
          }}>
            {trend}
          </span>
        )}
      </div>
      {sub && <div style={{ fontSize: 11, color: '#9CA3AF', marginTop: 8, paddingLeft: 54 }}>{sub}</div>}
    </div>
  );
}

const CustomTooltip = ({ active, payload, label }: any) => {
  if (!active || !payload?.length) return null;
  return (
    <div style={{
      background: '#fff', border: '1px solid #E2E4E9',
      borderRadius: 10, padding: '10px 14px',
      boxShadow: '0 4px 12px rgba(0,0,0,0.08)', fontSize: 13,
    }}>
      <p style={{ fontWeight: 600, marginBottom: 6, color: '#374151' }}>{label}</p>
      {payload.map((p: any, i: number) => (
        <p key={i} style={{ color: p.color, margin: '2px 0' }}>
          {p.name} : <strong>{p.value}</strong>
        </p>
      ))}
    </div>
  );
};

export default function DashboardPage() {
  const [data,    setData]    = useState<DashboardData | null>(null);
  const [loading, setLoading] = useState(true);
  const [period,  setPeriod]  = useState(30);
  const [exporting, setExporting] = useState(false);

  useEffect(() => {
    analyticsAPI.dashboard()
      .then(res => setData(res.data))
      .catch(() => toast.error('Impossible de charger le dashboard'))
      .finally(() => setLoading(false));
  }, []);

  const handleExport = async () => {
    setExporting(true);
    try {
      // Export côté client avec jsPDF
      const { jsPDF } = await import('jspdf');
      const doc = new jsPDF();

      doc.setFontSize(20);
      doc.setTextColor(15, 23, 42);
      doc.text('AGB — Rapport Analytics KYC', 20, 25);

      doc.setFontSize(11);
      doc.setTextColor(107, 114, 128);
      doc.text(`Généré le ${new Date().toLocaleDateString('fr-FR')} à ${new Date().toLocaleTimeString('fr-FR')}`, 20, 35);

      // Ligne séparatrice
      doc.setDrawColor(226, 228, 233);
      doc.line(20, 40, 190, 40);

      // Résumé
      doc.setFontSize(14);
      doc.setTextColor(15, 23, 42);
      doc.text('Résumé général', 20, 52);

      if (data) {
        const rows = [
          ['Total prédictions',        data.summary.total_predictions.toString()],
          ['Images analysées',         data.summary.total_images.toString()],
          ['Prédictions (30 jours)',   data.summary.predictions_last_30d.toString()],
          ['Prédictions (7 jours)',    data.summary.predictions_last_7d.toString()],
          ['Confiance genre moyenne',  `${Math.round(data.summary.avg_gender_confidence * 100)}%`],
          ['Confiance âge moyenne',    `${Math.round(data.summary.avg_age_confidence * 100)}%`],
          ['Temps traitement moyen',   `${Math.round(data.summary.avg_processing_time_ms)} ms`],
        ];

        let y = 62;
        rows.forEach(([label, val], i) => {
          doc.setFillColor(i % 2 === 0 ? 248 : 255, i % 2 === 0 ? 250 : 255, i % 2 === 0 ? 251 : 255);
          doc.rect(20, y - 5, 170, 10, 'F');
          doc.setFontSize(10);
          doc.setTextColor(55, 65, 81);
          doc.text(label, 24, y + 1);
          doc.setTextColor(29, 158, 117);
          doc.setFont('helvetica', 'bold');
          doc.text(val, 160, y + 1);
          doc.setFont('helvetica', 'normal');
          y += 12;
        });

        // Distribution genre
        y += 8;
        doc.setFontSize(14);
        doc.setTextColor(15, 23, 42);
        doc.text('Distribution par genre', 20, y);
        y += 12;

        const total = data.gender_distribution.male + data.gender_distribution.female;
        const malePct   = total > 0 ? Math.round(data.gender_distribution.male   / total * 100) : 0;
        const femalePct = total > 0 ? Math.round(data.gender_distribution.female / total * 100) : 0;

        doc.setFontSize(10);
        doc.setTextColor(55, 65, 81);
        doc.text(`Masculin : ${data.gender_distribution.male} (${malePct}%)`, 24, y);
        y += 8;
        doc.text(`Féminin  : ${data.gender_distribution.female} (${femalePct}%)`, 24, y);
        y += 16;

        // Distribution âge
        doc.setFontSize(14);
        doc.setTextColor(15, 23, 42);
        doc.text('Distribution par tranche d\'âge', 20, y);
        y += 12;

        data.age_distribution.forEach((item, i) => {
          doc.setFillColor(i % 2 === 0 ? 248 : 255, i % 2 === 0 ? 250 : 255, i % 2 === 0 ? 251 : 255);
          doc.rect(20, y - 5, 170, 10, 'F');
          doc.setFontSize(10);
          doc.setTextColor(55, 65, 81);
          doc.text(item.group, 24, y + 1);
          doc.setTextColor(83, 74, 183);
          doc.setFont('helvetica', 'bold');
          doc.text(item.count.toString(), 160, y + 1);
          doc.setFont('helvetica', 'normal');
          y += 12;
        });
      }

      doc.setFontSize(9);
      doc.setTextColor(156, 163, 175);
      doc.text('AGB — Age & Gender Banking | Institut Universitaire de la Côte, Cameroun', 20, 285);

      doc.save(`agb_rapport_${new Date().toISOString().split('T')[0]}.pdf`);
      toast.success('Rapport PDF exporté !');
    } catch (e) {
      toast.error('Erreur lors de l\'export PDF');
    } finally {
      setExporting(false);
    }
  };

  if (loading) return (
    <div style={{ display: 'flex', justifyContent: 'center', alignItems: 'center', height: '60vh' }}>
      <div style={{ textAlign: 'center' }}>
        <div className="spinner" style={{ width: 36, height: 36, borderTopColor: '#1D9E75', borderColor: '#E1F5EE', margin: '0 auto 12px' }} />
        <p style={{ color: '#6B7280' }}>Chargement des statistiques…</p>
      </div>
    </div>
  );

  if (!data || data.summary.total_predictions === 0) return (
    <div style={{ padding: '28px 24px', maxWidth: 800, margin: '0 auto', textAlign: 'center' }}>
      <div style={{ fontSize: 56, marginBottom: 16 }}>📊</div>
      <h2 style={{ color: '#0F172A', marginBottom: 8 }}>Aucune donnée disponible</h2>
      <p style={{ color: '#6B7280' }}>
        Effectuez des prédictions pour voir les statistiques apparaître ici.
      </p>
    </div>
  );

  const genderPieData = [
    { name: 'Masculin', value: data.gender_distribution.male },
    { name: 'Féminin',  value: data.gender_distribution.female },
  ];
  const totalGender = genderPieData.reduce((s, d) => s + d.value, 0);

  // Données radar pour les tranches d'âge
  const radarData = data.age_distribution.map(d => ({
    group: d.group,
    count: d.count,
  }));

  return (
    <div style={{ padding: '20px 16px', maxWidth: 1200, margin: '0 auto' }}>

      {/* Header */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: 24, flexWrap: 'wrap', gap: 12 }}>
        <div>
          <h1 style={{ fontSize: 22, fontWeight: 700, color: '#0F172A' }}>Tableau de bord KYC</h1>
          <p style={{ color: '#6B7280', marginTop: 4, fontSize: 14 }}>
            Segmentation client — Analyse démographique automatisée
          </p>
        </div>
        <div style={{ display: 'flex', gap: 10, alignItems: 'center', flexWrap: 'wrap' }}>
          <select
            value={period}
            onChange={e => setPeriod(Number(e.target.value))}
            style={{
              padding: '8px 14px', border: '1.5px solid #E2E4E9',
              borderRadius: 8, fontSize: 13, background: '#fff', cursor: 'pointer',
            }}
          >
            <option value={7}>7 derniers jours</option>
            <option value={30}>30 derniers jours</option>
          </select>
          <button
            onClick={handleExport}
            disabled={exporting}
            className="btn-primary"
            style={{ display: 'flex', alignItems: 'center', gap: 6, opacity: exporting ? 0.7 : 1 }}
          >
            {exporting ? <><span className="spinner" /> Export...</> : '📄 Exporter PDF'}
          </button>
        </div>
      </div>

      {/* Cartes résumé */}
      <div style={{
        display: 'grid',
        gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))',
        gap: 14, marginBottom: 24,
      }}>
        <StatCard
          icon="🔍" label="Total prédictions"
          value={data.summary.total_predictions.toLocaleString()}
          color="#1D9E75"
          trend={`+${data.summary.predictions_last_7d} cette sem.`}
        />
        <StatCard
          icon="🖼️" label="Images analysées"
          value={data.summary.total_images.toLocaleString()}
          color="#534AB7"
        />
        <StatCard
          icon="📅" label="Prédictions 30j"
          value={data.summary.predictions_last_30d.toLocaleString()}
          color="#BA7517"
        />
        <StatCard
          icon="⚡" label="Temps moyen"
          value={`${Math.round(data.summary.avg_processing_time_ms)} ms`}
          sub={`Genre: ${Math.round(data.summary.avg_gender_confidence * 100)}% | Âge: ${Math.round(data.summary.avg_age_confidence * 100)}%`}
          color="#378ADD"
        />
      </div>

      {/* Ligne 1 : Genre + Âge bar */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(300px, 1fr))', gap: 16, marginBottom: 16 }}>

        {/* Pie genre */}
        <div className="card" style={{ padding: 22 }}>
          <h3 style={{ fontSize: 14, fontWeight: 600, color: '#0F172A', marginBottom: 4 }}>
            Répartition par genre
          </h3>
          <p style={{ fontSize: 12, color: '#9CA3AF', marginBottom: 16 }}>30 derniers jours</p>
          <div style={{ display: 'flex', alignItems: 'center', gap: 16 }}>
            <ResponsiveContainer width={140} height={140}>
              <PieChart>
                <Pie data={genderPieData} dataKey="value" cx="50%" cy="50%"
                  outerRadius={60} innerRadius={35} strokeWidth={2}>
                  {genderPieData.map((_, i) => <Cell key={i} fill={GENDER_COLORS[i]} />)}
                </Pie>
                <Tooltip content={<CustomTooltip />} />
              </PieChart>
            </ResponsiveContainer>
            <div style={{ flex: 1 }}>
              {genderPieData.map((d, i) => {
                const pct = totalGender > 0 ? Math.round(d.value / totalGender * 100) : 0;
                return (
                  <div key={d.name} style={{ marginBottom: 12 }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 4 }}>
                      <span style={{ fontSize: 13, display: 'flex', alignItems: 'center', gap: 6 }}>
                        <span style={{ width: 10, height: 10, borderRadius: '50%', background: GENDER_COLORS[i], display: 'inline-block' }} />
                        {d.name}
                      </span>
                      <span style={{ fontSize: 13, fontWeight: 700, color: GENDER_COLORS[i] }}>{pct}%</span>
                    </div>
                    <div style={{ height: 6, background: '#F1F5F9', borderRadius: 4 }}>
                      <div style={{ height: '100%', width: `${pct}%`, background: GENDER_COLORS[i], borderRadius: 4, transition: 'width 1s ease' }} />
                    </div>
                    <span style={{ fontSize: 11, color: '#9CA3AF' }}>{d.value.toLocaleString()} prédictions</span>
                  </div>
                );
              })}
            </div>
          </div>
        </div>

        {/* Bar chart âge */}
        <div className="card" style={{ padding: 22 }}>
          <h3 style={{ fontSize: 14, fontWeight: 600, color: '#0F172A', marginBottom: 4 }}>
            Distribution par tranche d'âge
          </h3>
          <p style={{ fontSize: 12, color: '#9CA3AF', marginBottom: 16 }}>Segmentation clients</p>
          <ResponsiveContainer width="100%" height={160}>
            <BarChart data={data.age_distribution} barSize={24}>
              <XAxis dataKey="group" tick={{ fontSize: 10, fill: '#9CA3AF' }} axisLine={false} tickLine={false} />
              <YAxis tick={{ fontSize: 10, fill: '#9CA3AF' }} axisLine={false} tickLine={false} />
              <Tooltip content={<CustomTooltip />} />
              <Bar dataKey="count" name="Clients" radius={[4, 4, 0, 0]}>
                {data.age_distribution.map((_, idx) => (
                  <Cell key={idx} fill={AGE_COLORS[idx % AGE_COLORS.length]} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Ligne 2 : Évolution + Radar */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(300px, 1fr))', gap: 16, marginBottom: 16 }}>

        {/* Line chart évolution */}
        {data.daily_evolution.length > 0 && (
          <div className="card" style={{ padding: 22 }}>
            <h3 style={{ fontSize: 14, fontWeight: 600, color: '#0F172A', marginBottom: 4 }}>
              Évolution temporelle
            </h3>
            <p style={{ fontSize: 12, color: '#9CA3AF', marginBottom: 16 }}>Prédictions par jour</p>
            <ResponsiveContainer width="100%" height={180}>
              <LineChart data={data.daily_evolution}>
                <CartesianGrid strokeDasharray="3 3" stroke="#F1F5F9" />
                <XAxis dataKey="date" tick={{ fontSize: 10, fill: '#9CA3AF' }} axisLine={false} tickLine={false}
                  tickFormatter={d => d.slice(5)} />
                <YAxis tick={{ fontSize: 10, fill: '#9CA3AF' }} axisLine={false} tickLine={false} />
                <Tooltip content={<CustomTooltip />} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Line type="monotone" dataKey="total_predictions" stroke="#1D9E75" strokeWidth={2.5}
                  dot={{ r: 3, fill: '#1D9E75' }} name="Total" />
                <Line type="monotone" dataKey="male_count" stroke="#378ADD" strokeWidth={2}
                  dot={{ r: 2 }} name="Masculin" />
                <Line type="monotone" dataKey="female_count" stroke="#D4537E" strokeWidth={2}
                  dot={{ r: 2 }} name="Féminin" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        )}

        {/* Radar chart âge */}
        <div className="card" style={{ padding: 22 }}>
          <h3 style={{ fontSize: 14, fontWeight: 600, color: '#0F172A', marginBottom: 4 }}>
            Profil démographique
          </h3>
          <p style={{ fontSize: 12, color: '#9CA3AF', marginBottom: 8 }}>Vue radar par tranche d'âge</p>
          <ResponsiveContainer width="100%" height={200}>
            <RadarChart data={radarData}>
              <PolarGrid stroke="#F1F5F9" />
              <PolarAngleAxis dataKey="group" tick={{ fontSize: 10, fill: '#6B7280' }} />
              <PolarRadiusAxis tick={{ fontSize: 9, fill: '#9CA3AF' }} />
              <Radar name="Clients" dataKey="count" stroke="#1D9E75" fill="#1D9E75" fillOpacity={0.25} strokeWidth={2} />
              <Tooltip content={<CustomTooltip />} />
            </RadarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Tableau récapitulatif segments */}
      <div className="card" style={{ padding: 22 }}>
        <h3 style={{ fontSize: 14, fontWeight: 600, color: '#0F172A', marginBottom: 16 }}>
          Segments clients — Recommandations bancaires
        </h3>
        <div style={{ overflowX: 'auto' }}>
          <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 13 }}>
            <thead>
              <tr style={{ background: '#F8FAFC' }}>
                {['Tranche d\'âge', 'Effectif', '% du total', 'Segment KYC', 'Produit recommandé'].map(h => (
                  <th key={h} style={{
                    padding: '10px 14px', textAlign: 'left',
                    fontSize: 11, fontWeight: 600, color: '#6B7280',
                    textTransform: 'uppercase', borderBottom: '1px solid #E2E4E9',
                  }}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {data.age_distribution.map((item, idx) => {
                const totalAll = data.age_distribution.reduce((s, d) => s + d.count, 0);
                const pct      = totalAll > 0 ? Math.round(item.count / totalAll * 100) : 0;
                const segments: Record<string, { label: string; color: string; product: string }> = {
                  '0-10':  { label: 'Mineur',         color: '#9CA3AF', product: 'Compte épargne jeune' },
                  '11-20': { label: 'Jeune',           color: '#534AB7', product: 'Livret étudiant' },
                  '21-30': { label: 'Jeune actif',     color: '#1D9E75', product: 'Crédit auto / Immobilier' },
                  '31-40': { label: 'Actif',           color: '#378ADD', product: 'Assurance vie / Épargne' },
                  '41-50': { label: 'Actif mature',    color: '#BA7517', product: 'Retraite / Investissement' },
                  '51-60': { label: 'Pré-retraite',    color: '#E24B4A', product: 'Plan retraite' },
                  '61+':   { label: 'Senior',          color: '#D4537E', product: 'Gestion patrimoine' },
                };
                const seg = segments[item.group] || { label: '—', color: '#9CA3AF', product: '—' };
                return (
                  <tr key={item.group} style={{ borderBottom: '1px solid #F1F5F9' }}
                    onMouseEnter={e => (e.currentTarget.style.background = '#F8FAFC')}
                    onMouseLeave={e => (e.currentTarget.style.background = 'transparent')}
                  >
                    <td style={{ padding: '12px 14px', fontWeight: 600 }}>
                      <span style={{ width: 10, height: 10, borderRadius: '50%', background: AGE_COLORS[idx], display: 'inline-block', marginRight: 8 }} />
                      {item.group} ans
                    </td>
                    <td style={{ padding: '12px 14px' }}>{item.count.toLocaleString()}</td>
                    <td style={{ padding: '12px 14px' }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                        <div style={{ flex: 1, height: 6, background: '#F1F5F9', borderRadius: 4, maxWidth: 80 }}>
                          <div style={{ height: '100%', width: `${pct}%`, background: AGE_COLORS[idx], borderRadius: 4 }} />
                        </div>
                        <span style={{ fontSize: 12, fontWeight: 600 }}>{pct}%</span>
                      </div>
                    </td>
                    <td style={{ padding: '12px 14px' }}>
                      <span style={{
                        padding: '3px 10px', borderRadius: 20, fontSize: 11, fontWeight: 600,
                        background: seg.color + '18', color: seg.color,
                      }}>{seg.label}</span>
                    </td>
                    <td style={{ padding: '12px 14px', color: '#6B7280', fontSize: 12 }}>{seg.product}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}