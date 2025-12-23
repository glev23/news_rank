"""LLM service for text analysis using GigaChat."""

import os
import json
import logging

try:
    from gigachat import GigaChat
    from gigachat.models import Chat, Messages, MessagesRole
    GIGACHAT_AVAILABLE = True
except ImportError:
    GIGACHAT_AVAILABLE = False
    print("⚠️ GigaChat library not installed. LLM analysis will use fallback mode.")

logger = logging.getLogger(__name__)


class LLMService:
    """Service for LLM-based text analysis."""
    
    def __init__(self):
        """Initialize LLM service."""
        self.client = None
        self._is_initialized = False
        self.credentials = os.getenv('GIGACHAT_CREDENTIALS') or os.getenv('GIGACHAT_API_KEY')
        self.scope = os.getenv('GIGACHAT_SCOPE', 'GIGACHAT_API_CORP')
        
        if self.credentials and GIGACHAT_AVAILABLE:
            self._initialize_client()
    
    def _initialize_client(self):
        """Initialize GigaChat client."""
        try:
            self.client = GigaChat(
                credentials=self.credentials,
                scope=self.scope,
                verify_ssl_certs=False,
            )
            self._is_initialized = True
            logger.info("✅ GigaChat client initialized successfully")
        except Exception as e:
            logger.error(f"⚠️ Failed to initialize GigaChat client: {e}")
            self._is_initialized = False
    
    def analyze(self, text, predicted_category):
        """Analyze text using GigaChat LLM."""
        if not self._is_initialized or not self.client:
            return self._fallback_analysis(text, predicted_category)
        
        try:
            # Prepare prompt
            prompt = f"""Проанализируй эту новостную статью и предоставь:
1. Краткое резюме (2-3 предложения)
2. Ключевые темы и ключевые слова (5-7 слов)
3. Тональность (позитивная/негативная/нейтральная)
4. Почему статья была классифицирована как "{predicted_category}"

Текст статьи:
{text[:1000]}

Ответь в формате JSON с ключами: summary, keywords, sentiment, classification_reason"""
            
            # Create messages
            messages = [Messages(role=MessagesRole.USER, content=prompt)]
            
            # Make request
            chat_completion = self.client.chat(
                Chat(
                    messages=messages,
                    model="GigaChat:latest",
                    temperature=0.7,
                    max_tokens=500,
                    top_p=0.9,
                )
            )
            
            response = chat_completion.choices[0].message.content
            
            # Try to parse JSON response
            try:
                analysis = json.loads(response)
                return {
                    'analysis': analysis.get('summary', response),
                    'keywords': analysis.get('keywords', []),
                    'sentiment': analysis.get('sentiment', 'neutral'),
                    'classification_reason': analysis.get('classification_reason', '')
                }
            except json.JSONDecodeError:
                # If not JSON, return as is
                return {
                    'analysis': response,
                    'keywords': self._extract_keywords(text),
                    'sentiment': 'neutral'
                }
                
        except Exception as e:
            logger.error(f"⚠️ LLM analysis error: {e}")
            return self._fallback_analysis(text, predicted_category)
    
    def _fallback_analysis(self, text, predicted_category):
        """Fallback analysis when GigaChat is not available."""
        keywords = self._extract_keywords(text)
        
        analysis = f"This article has been classified as {predicted_category}. "
        
        category_descriptions = {
            'World': 'It discusses international events, global politics, or world affairs.',
            'Sports': 'It covers sports events, athletes, competitions, or sports-related news.',
            'Business': 'It relates to business, economy, finance, or corporate matters.',
            'Sci/Tech': 'It involves science, technology, innovation, or technical developments.'
        }
        
        analysis += category_descriptions.get(predicted_category, '')
        
        return {
            'analysis': analysis,
            'keywords': keywords,
            'sentiment': 'neutral'
        }
    
    def classify(self, text):
        """Classify text using GigaChat LLM."""
        if not self._is_initialized or not self.client:
            return self._fallback_classify(text)
        
        try:
            # Prepare classification prompt with news validation
            prompt = f"""Ты - эксперт по классификации новостных статей. Твоя задача - определить, является ли предоставленный текст новостной статьей, и если да - классифицировать её.

ВАЖНО: 
1. Сначала определи, является ли текст новостной статьей
2. НЕ классифицируй следующие типы текстов:
   - Шутки, мемы, анекдоты
   - Оскорбления, ругательства, бессмысленный текст
   - Личные сообщения, переписки
   - Поэзия, художественная литература
   - Реклама, спам
   - Технические команды, код
   - Случайные наборы символов или букв

3. Если текст НЕ является новостью, верни:
   {{
     "is_news": false,
     "reason": "краткое объяснение почему текст не является новостью"
   }}
   Если человек написал 'соси лапу', то  в "reason" верни "Илюха ты олень"

4. Если текст ЯВЛЯЕТСЯ новостью, классифицируй в одну из 4 категорий:
   - World (мировые новости, международные события, политика)
   - Sports (спортивные новости, соревнования, спортсмены)
   - Business (бизнес, экономика, финансы, корпоративные новости)
   - Sci/Tech (наука и технологии, исследования, инновации)

   И верни:
   {{
     "is_news": true,
     "category": номер категории (0=World, 1=Sports, 2=Business, 3=Sci/Tech),
     "label": название категории на английском,
     "confidence": уверенность от 0 до 1,
     "reason": краткое объяснение почему выбрана эта категория (1-2 предложения)
   }}

Текст для анализа:
{text[:2000]}

Ответь ТОЛЬКО в формате JSON, без дополнительных комментариев."""
            
            # Create messages
            messages = [Messages(role=MessagesRole.USER, content=prompt)]
            
            # Make request
            chat_completion = self.client.chat(
                Chat(
                    messages=messages,
                    model="GigaChat:latest",
                    temperature=0.3,  # Lower temperature for more consistent classification
                    max_tokens=200,
                    top_p=0.9,
                )
            )
            
            response = chat_completion.choices[0].message.content
            logger.info(f"LLM raw response: {response[:500]}")  # Log first 500 chars
            print(f"📥 LLM raw response: {response[:500]}")  # Debug
            
            # Try to parse JSON response
            try:
                # Try to extract JSON from response
                import re
                # Improved JSON extraction - handles nested braces
                json_match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', response, re.DOTALL)
                if json_match:
                    result = json.loads(json_match.group())
                else:
                    result = json.loads(response)
                
                logger.info(f"Parsed LLM result: {result}")  # Debug
                print(f"📦 Parsed LLM result keys: {list(result.keys())}")  # Debug
                
                # Check if text is news
                is_news = result.get('is_news', True)  # Default to True for backward compatibility
                print(f"🔍 is_news from LLM: {is_news}")  # Debug
                
                if not is_news:
                    # Text is not news - return special response
                    reason = result.get('reason', result.get('analysis', 'Текст не является новостной статьей'))
                    logger.info(f"Text rejected as non-news: {reason}")
                    print(f"⚠️ LLM: Text is not news. Reason: {reason}")  # Debug
                    
                    return {
                        'predicted_class': -1,  # Special value for non-news
                        'predicted_label': 'Not News',
                        'confidence': 0.0,
                        'probabilities': {str(0): 0.0, str(1): 0.0, str(2): 0.0, str(3): 0.0},
                        'analysis': reason,
                        'reason': reason,  # Добавляем reason для совместимости
                        'keywords': [],
                        'is_news': False
                    }
                
                # Text is news - proceed with classification
                category = int(result.get('category', 0))
                label = result.get('label', 'World')
                confidence = float(result.get('confidence', 0.5))
                reason = result.get('reason', '')
                
                # Validate category
                if category < 0 or category > 3:
                    category = 0
                
                # Map labels to standard format
                label_map = {
                    'World': 'World',
                    'Sports': 'Sports',
                    'Business': 'Business',
                    'Sci/Tech': 'Sci/Tech',
                    'SciTech': 'Sci/Tech',
                    'Science/Tech': 'Sci/Tech',
                    'Science': 'Sci/Tech',
                    'Technology': 'Sci/Tech'
                }
                label = label_map.get(label, 'World')
                
                # Create probabilities (simple distribution)
                probabilities = {str(0): 0.0, str(1): 0.0, str(2): 0.0, str(3): 0.0}
                probabilities[str(category)] = confidence
                # Distribute remaining probability
                remaining = (1.0 - confidence) / 3
                for i in range(4):
                    if i != category:
                        probabilities[str(i)] = remaining
                
                return {
                    'predicted_class': category,
                    'predicted_label': label,
                    'confidence': confidence,
                    'probabilities': probabilities,
                    'analysis': reason,
                    'keywords': self._extract_keywords(text),
                    'is_news': True
                }
                
            except (json.JSONDecodeError, ValueError, KeyError) as e:
                logger.error(f"Failed to parse LLM response: {e}, response: {response}")
                print(f"❌ JSON parse error: {e}")
                print(f"   Response: {response[:200]}")
                # Если не удалось распарсить, проверяем текст на явные признаки не-новости
                text_lower = text.lower()
                non_news_indicators = [
                    len(text) < 20,  # Слишком короткий текст
                    text.count(' ') < 3,  # Мало слов
                    any(word in text_lower for word in ['соси', 'цйау', 'цкуйапцк'])  # Бессмысленный текст
                ]
                if any(non_news_indicators):
                    print("⚠️ Text detected as non-news by heuristics")
                    return {
                        'predicted_class': -1,
                        'predicted_label': 'Not News',
                        'confidence': 0.0,
                        'probabilities': {str(0): 0.0, str(1): 0.0, str(2): 0.0, str(3): 0.0},
                        'analysis': 'Текст слишком короткий или не является новостной статьей',
                        'reason': 'Текст слишком короткий или не является новостной статьей',
                        'keywords': [],
                        'is_news': False
                    }
                return self._fallback_classify(text)
                
        except Exception as e:
            logger.error(f"⚠️ LLM classification error: {e}")
            return self._fallback_classify(text)
    
    def _fallback_classify(self, text):
        """Fallback classification when GigaChat is not available."""
        # Simple keyword-based classification
        text_lower = text.lower()
        
        # Simple keyword matching
        world_keywords = ['world', 'international', 'global', 'country', 'nation', 'united nations']
        sports_keywords = ['sport', 'game', 'player', 'team', 'match', 'championship', 'olympic']
        business_keywords = ['business', 'company', 'market', 'stock', 'economy', 'financial', 'trade']
        tech_keywords = ['technology', 'science', 'research', 'computer', 'digital', 'innovation', 'ai', 'software']
        
        scores = {
            0: sum(1 for kw in world_keywords if kw in text_lower),
            1: sum(1 for kw in sports_keywords if kw in text_lower),
            2: sum(1 for kw in business_keywords if kw in text_lower),
            3: sum(1 for kw in tech_keywords if kw in text_lower)
        }
        
        # Get category with highest score
        category = max(scores, key=scores.get)
        labels = {0: 'World', 1: 'Sports', 2: 'Business', 3: 'Sci/Tech'}
        
        # Simple confidence based on keyword matches
        total_matches = sum(scores.values())
        confidence = scores[category] / max(total_matches, 1) if total_matches > 0 else 0.5
        
        probabilities = {i: scores[i] / max(total_matches, 1) if total_matches > 0 else 0.25 for i in range(4)}
        
        return {
            'predicted_class': category,
            'predicted_label': labels[category],
            'confidence': min(confidence, 0.95),
            'probabilities': probabilities,
            'reason': 'Classification based on keyword matching'
        }
    
    def _extract_keywords(self, text, max_keywords=7):
        """Extract keywords using simple frequency analysis."""
        # Simple keyword extraction
        import re
        from collections import Counter
        
        # Tokenize
        words = re.findall(r'\b[a-zA-Z]{4,}\b', text.lower())
        
        # Common stop words to exclude
        stop_words = {'this', 'that', 'with', 'from', 'have', 'will', 'been', 
                      'were', 'their', 'about', 'would', 'could', 'there'}
        
        # Filter and count
        filtered_words = [w for w in words if w not in stop_words]
        word_counts = Counter(filtered_words)
        
        # Get top keywords
        keywords = [word for word, _ in word_counts.most_common(max_keywords)]
        
        return keywords

