import type { Aspect, Sentiment, ThemeMode } from './types';

export const LABELS: Sentiment[] = ['positive', 'neutral', 'negative', 'others'];
export const ASPECTS: Aspect[] = ['food_taste', 'ambience', 'price', 'service', 'cleanliness'];

export const SENTIMENT_NAME: Record<Sentiment, string> = {
  positive: 'Positif',
  neutral: 'Netral',
  negative: 'Negatif',
  others: 'Lainnya',
};

export const ASPECT_NAME: Record<Aspect, string> = {
  food_taste: 'Rasa',
  ambience: 'Suasana',
  price: 'Harga',
  service: 'Pelayanan',
  cleanliness: 'Kebersihan',
};

export const ASPECT_FULL_NAME: Record<Aspect, string> = {
  food_taste: 'Rasa makanan',
  ambience: 'Suasana tempat',
  price: 'Harga',
  service: 'Pelayanan',
  cleanliness: 'Kebersihan',
};

export const AUG_ORDER = ['Original', 'EDA_Semantic', 'EDA_Insertion', 'BT_JP', 'BT_RU'];
export const AUG_NAME: Record<string, string> = {
  Original: 'Original',
  EDA_Semantic: 'EDA Semantic',
  EDA_Insertion: 'EDA Insertion',
  BT_JP: 'BT Jepang',
  BT_RU: 'BT Rusia',
};

export const APPROACH_ORDER = [
  'DT - BoW',
  'DT - N-gram',
  'DT - TF-IDF',
  'BiLSTM',
  'IndoBERTweet',
  'IndoBERTweet + LoRA',
  'IndoBERTweet Optimized',
  'IndoBERTweet + LoRA Optimized',
];

export function getSentimentHex(s: Sentiment, theme: ThemeMode): string {
  if (theme === 'dark') {
    switch (s) {
      case 'positive': return '#34D399';
      case 'neutral': return '#94A3B8';
      case 'negative': return '#F87171';
      case 'others': return '#FBBF24';
    }
  }
  switch (s) {
    case 'positive': return '#15803D';
    case 'neutral': return '#64748B';
    case 'negative': return '#D63E2A';
    case 'others': return '#C27803';
  }
}

export function getApproachHex(approach: string, theme: ThemeMode): string {
  const dark = theme === 'dark';
  const map: Record<string, string> = {
    'DT - BoW': dark ? '#64748B' : '#94A3B8',
    'DT - N-gram': dark ? '#7C8BA1' : '#6B7A8F',
    'DT - TF-IDF': dark ? '#4F5D73' : '#B0BAC7',
    BiLSTM: dark ? '#D4A373' : '#8C6239',
    IndoBERTweet: dark ? '#5E8BFF' : '#264E98',
    'IndoBERTweet + LoRA': dark ? '#FBBF24' : '#C27803',
    'IndoBERTweet Optimized': dark ? '#34D399' : '#15803D',
    'IndoBERTweet + LoRA Optimized': dark ? '#F05D48' : '#D63E2A',
  };
  return map[approach] || (dark ? '#94A3B8' : '#4E5663');
}

export function preprocessClient(text: string): string {
  return text
    .toLowerCase()
    .trim()
    .replace(/[^a-z0-9\s]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

export function formatPct(v: number | null | undefined, digits = 2): string {
  if (v == null || Number.isNaN(v)) return '—';
  return `${(v * 100).toFixed(digits)}%`;
}
