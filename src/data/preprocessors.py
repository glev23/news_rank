"""
Модуль для предобработки текстовых данных AG News Dataset.
Содержит функции для очистки, токенизации и нормализации текста.
"""

import re
import string
from typing import List, Optional
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer, PorterStemmer


class TextPreprocessor:
    """
    Класс для предобработки текстовых данных новостей.
    
    Основные функции:
    - Очистка HTML тегов и специальных символов
    - Удаление URL и email адресов
    - Приведение к нижнему регистру
    - Токенизация
    - Удаление стоп-слов
    - Лемматизация/стемминг
    """
    
    def __init__(
        self,
        remove_stopwords: bool = True,
        lemmatize: bool = False,
        stem: bool = False,
        lowercase: bool = True,
        remove_punctuation: bool = True,
        remove_numbers: bool = False
    ):
        """
        Инициализация препроцессора.
        
        Args:
            remove_stopwords: Удалять стоп-слова
            lemmatize: Применять лемматизацию
            stem: Применять стемминг
            lowercase: Приводить к нижнему регистру
            remove_punctuation: Удалять пунктуацию
            remove_numbers: Удалять числа
        """
        self.remove_stopwords = remove_stopwords
        self.lemmatize = lemmatize
        self.stem = stem
        self.lowercase = lowercase
        self.remove_punctuation = remove_punctuation
        self.remove_numbers = remove_numbers
        
        # Загружаем NLTK ресурсы
        self._download_nltk_resources()
        
        # Инициализируем инструменты
        if self.remove_stopwords:
            self.stop_words = set(stopwords.words('english'))
        else:
            self.stop_words = set()
            
        if self.lemmatize:
            self.lemmatizer = WordNetLemmatizer()
            
        if self.stem:
            self.stemmer = PorterStemmer()
    
    @staticmethod
    def _download_nltk_resources():
        """Загрузка необходимых NLTK ресурсов."""
        resources = ['punkt', 'stopwords', 'wordnet', 'averaged_perceptron_tagger']
        for resource in resources:
            try:
                nltk.data.find(f'tokenizers/{resource}')
            except LookupError:
                try:
                    nltk.download(resource, quiet=True)
                except:
                    pass
    
    def clean_html(self, text: str) -> str:
        """Удаление HTML тегов."""
        html_pattern = re.compile(r'<.*?>')
        return html_pattern.sub('', text)
    
    def clean_urls(self, text: str) -> str:
        """Удаление URL адресов."""
        url_pattern = re.compile(r'https?://\S+|www\.\S+')
        return url_pattern.sub('', text)
    
    def clean_emails(self, text: str) -> str:
        """Удаление email адресов."""
        email_pattern = re.compile(r'\S+@\S+')
        return email_pattern.sub('', text)
    
    def clean_special_chars(self, text: str) -> str:
        """Удаление специальных символов."""
        # Сохраняем буквы, цифры и пробелы
        text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
        # Удаляем множественные пробелы
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    def clean_escaped_chars(self, text: str) -> str:
        """Обработка escaped символов."""
        text = text.replace('\\n', ' ')
        text = text.replace('\\t', ' ')
        text = text.replace('\\r', ' ')
        text = text.replace('\\"', '"')
        text = text.replace("\\'", "'")
        return text
    
    def remove_extra_whitespace(self, text: str) -> str:
        """Удаление лишних пробелов."""
        return ' '.join(text.split())
    
    def basic_clean(self, text: str) -> str:
        """
        Базовая очистка текста.
        
        Args:
            text: Исходный текст
            
        Returns:
            Очищенный текст
        """
        if not isinstance(text, str):
            text = str(text)
        
        # Приведение к нижнему регистру
        if self.lowercase:
            text = text.lower()
        
        # Обработка escaped символов
        text = self.clean_escaped_chars(text)
        
        # Удаление HTML
        text = self.clean_html(text)
        
        # Удаление URL и email
        text = self.clean_urls(text)
        text = self.clean_emails(text)
        
        # Удаление специальных символов
        text = self.clean_special_chars(text)
        
        # Удаление лишних пробелов
        text = self.remove_extra_whitespace(text)
        
        return text
    
    def tokenize(self, text: str) -> List[str]:
        """
        Токенизация текста.
        
        Args:
            text: Текст для токенизации
            
        Returns:
            Список токенов
        """
        try:
            tokens = word_tokenize(text)
        except:
            # Fallback на простую токенизацию по пробелам
            tokens = text.split()
        
        return tokens
    
    def process_tokens(self, tokens: List[str]) -> List[str]:
        """
        Обработка токенов (удаление стоп-слов, лемматизация, стемминг).
        
        Args:
            tokens: Список токенов
            
        Returns:
            Обработанные токены
        """
        processed_tokens = []
        
        for token in tokens:
            # Пропускаем пустые токены
            if not token:
                continue
            
            # Удаляем пунктуацию
            if self.remove_punctuation:
                if token in string.punctuation:
                    continue
            
            # Удаляем числа
            if self.remove_numbers:
                if token.isdigit():
                    continue
            
            # Удаляем стоп-слова
            if self.remove_stopwords:
                if token.lower() in self.stop_words:
                    continue
            
            # Лемматизация
            if self.lemmatize:
                token = self.lemmatizer.lemmatize(token)
            
            # Стемминг
            if self.stem:
                token = self.stemmer.stem(token)
            
            processed_tokens.append(token)
        
        return processed_tokens
    
    def preprocess(self, text: str, return_tokens: bool = False) -> str | List[str]:
        """
        Полная предобработка текста.
        
        Args:
            text: Исходный текст
            return_tokens: Возвращать список токенов вместо строки
            
        Returns:
            Обработанный текст или список токенов
        """
        # Базовая очистка
        text = self.basic_clean(text)
        
        # Токенизация
        tokens = self.tokenize(text)
        
        # Обработка токенов
        tokens = self.process_tokens(tokens)
        
        if return_tokens:
            return tokens
        else:
            return ' '.join(tokens)
    
    def preprocess_dataframe(
        self,
        df: pd.DataFrame,
        text_columns: List[str],
        output_column: str = 'cleaned_text',
        combine_columns: bool = True
    ) -> pd.DataFrame:
        """
        Предобработка DataFrame с текстовыми колонками.
        
        Args:
            df: DataFrame с данными
            text_columns: Список названий колонок для обработки
            output_column: Название выходной колонки
            combine_columns: Объединять ли колонки перед обработкой
            
        Returns:
            DataFrame с добавленной колонкой обработанного текста
        """
        df = df.copy()
        
        if combine_columns:
            # Объединяем все текстовые колонки
            df['_combined'] = df[text_columns].apply(
                lambda row: ' '.join(row.values.astype(str)), axis=1
            )
            df[output_column] = df['_combined'].apply(self.preprocess)
            df = df.drop('_combined', axis=1)
        else:
            # Обрабатываем каждую колонку отдельно
            for col in text_columns:
                new_col = f'{col}_cleaned'
                df[new_col] = df[col].apply(self.preprocess)
        
        return df


class AGNewsPreprocessor(TextPreprocessor):
    """
    Специализированный препроцессор для датасета AG News.
    """
    
    def __init__(self, **kwargs):
        """Инициализация с настройками для AG News."""
        super().__init__(**kwargs)
    
    def preprocess_ag_news(
        self,
        df: pd.DataFrame,
        save_path: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Предобработка датасета AG News.
        
        Args:
            df: DataFrame с AG News данными (должен содержать Title и Description)
            save_path: Путь для сохранения обработанных данных
            
        Returns:
            DataFrame с обработанными данными
        """
        df = df.copy()
        
        # Проверяем наличие необходимых колонок
        required_cols = ['Title', 'Description']
        if not all(col in df.columns for col in required_cols):
            raise ValueError(f"DataFrame должен содержать колонки: {required_cols}")
        
        # Обрабатываем Title и Description отдельно
        print("📝 Обработка заголовков...")
        df['title_cleaned'] = df['Title'].apply(self.preprocess)
        
        print("📝 Обработка описаний...")
        df['description_cleaned'] = df['Description'].apply(self.preprocess)
        
        # Создаем объединенный текст
        print("📝 Создание combined_text...")
        df['combined_text'] = df['Title'] + ' ' + df['Description']
        df['combined_text_cleaned'] = df['combined_text'].apply(self.preprocess)
        
        # Вычисляем статистику
        df['cleaned_word_count'] = df['combined_text_cleaned'].apply(
            lambda x: len(x.split())
        )
        df['cleaned_char_count'] = df['combined_text_cleaned'].apply(len)
        
        # Сохраняем если указан путь
        if save_path:
            print(f"💾 Сохранение в {save_path}...")
            df.to_csv(save_path, index=False)
            print("✅ Данные сохранены")
        
        return df


def create_default_preprocessor(
    for_embeddings: str = 'tfidf'
) -> TextPreprocessor:
    """
    Создание препроцессора с настройками по умолчанию для разных типов эмбеддингов.
    
    Args:
        for_embeddings: Тип эмбеддингов ('tfidf', 'word2vec', 'bert', etc.)
        
    Returns:
        Настроенный препроцессор
    """
    if for_embeddings in ['tfidf', 'word2vec', 'fasttext']:
        # Для классических эмбеддингов - полная предобработка
        return TextPreprocessor(
            remove_stopwords=True,
            lemmatize=True,
            stem=False,
            lowercase=True,
            remove_punctuation=True,
            remove_numbers=False
        )
    elif for_embeddings in ['bert', 'jina', 'multilingual_e5', 'bge']:
        # Для трансформеров - минимальная предобработка
        return TextPreprocessor(
            remove_stopwords=False,
            lemmatize=False,
            stem=False,
            lowercase=False,
            remove_punctuation=False,
            remove_numbers=False
        )
    else:
        # По умолчанию - средний уровень предобработки
        return TextPreprocessor(
            remove_stopwords=True,
            lemmatize=False,
            stem=False,
            lowercase=True,
            remove_punctuation=True,
            remove_numbers=False
        )


if __name__ == "__main__":
    # Пример использования
    print("=" * 60)
    print("ТЕСТ PREPROCESSOR")
    print("=" * 60)
    
    # Тестовый текст
    test_text = """
    <html>Reuters - Short-sellers, Wall Street's dwindling\\nband of ultra-cynics, 
    are seeing green again. Check https://example.com or email test@example.com
    """
    
    print(f"\n📄 Исходный текст:\n{test_text}")
    
    # Создаем препроцессор
    preprocessor = TextPreprocessor(
        remove_stopwords=True,
        lemmatize=True,
        lowercase=True
    )
    
    # Обрабатываем
    cleaned = preprocessor.preprocess(test_text)
    print(f"\n✅ Очищенный текст:\n{cleaned}")
    
    # С токенами
    tokens = preprocessor.preprocess(test_text, return_tokens=True)
    print(f"\n🔤 Токены:\n{tokens}")
    
    print("\n" + "=" * 60)
    print("✅ ТЕСТ ЗАВЕРШЕН")
    print("=" * 60)

