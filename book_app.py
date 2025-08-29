import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma

# Configure page
st.set_page_config(
    page_title="📚 Book Recommendation System",
    page_icon="📚",
    layout="wide"
)

# Cache functions for better performance
@st.cache_data
def load_books_data():
    """Load the processed books data"""
    if os.path.exists("books_with_emotions.csv"):
        return pd.read_csv("books_with_emotions.csv")
    elif os.path.exists("books_with_categories.csv"):
        return pd.read_csv("books_with_categories.csv")
    elif os.path.exists("books_cleaned.csv"):
        return pd.read_csv("books_cleaned.csv")
    else:
        st.error("No processed book data found. Please run the data processing pipeline first.")
        return None

@st.cache_resource
def initialize_vector_db():
    """Initialize the vector database for semantic search"""
    try:
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        if os.path.exists("./chroma_db"):
            db_books = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
            return db_books
        else:
            st.warning("Vector database not found. Semantic search will be unavailable.")
            return None
    except Exception as e:
        st.error(f"Error initializing vector database: {e}")
        return None

def retrieve_semantic_recommendations(query: str, top_k: int = 15) -> pd.DataFrame:
    """Get semantic recommendations based on query"""
    if st.session_state.get('vector_db') is None:
        return pd.DataFrame()

    try:
        recs = st.session_state.vector_db.similarity_search(query, k=50)
        books_list = []
        for rec in recs:
            try:
                isbn_str = rec.page_content.split()[0].strip().replace('"', '')
                books_list.append(int(isbn_str))
            except (ValueError, IndexError):
                continue

        return st.session_state.books[st.session_state.books["isbn13"].isin(books_list)].head(top_k)
    except Exception as e:
        st.error(f"Error in semantic search: {e}")
        return pd.DataFrame()

# Initialize session state
if 'books' not in st.session_state:
    st.session_state.books = load_books_data()

if 'vector_db' not in st.session_state:
    st.session_state.vector_db = initialize_vector_db()

# Main app
def main():
    st.title("📚 Book Recommendation System")
    st.markdown("*Discover your next favorite book using AI-powered recommendations*")

    if st.session_state.books is None:
        return

    books = st.session_state.books

    # Sidebar
    st.sidebar.header("🔧 Filters")

    # Category filter
    if 'simple_categories' in books.columns:
        categories = ['All'] + list(books['simple_categories'].dropna().unique())
        selected_category = st.sidebar.selectbox("Category", categories)
    else:
        selected_category = 'All'

    # Rating filter
    if 'average_rating' in books.columns:
        min_rating = st.sidebar.slider(
            "Minimum Rating",
            min_value=0.0,
            max_value=5.0,
            value=0.0,
            step=0.1
        )
    else:
        min_rating = 0.0

    # Page count filter
    if 'num_pages' in books.columns:
        page_range = st.sidebar.slider(
            "Page Count Range",
            min_value=int(books['num_pages'].min()) if not books['num_pages'].isna().all() else 0,
            max_value=int(books['num_pages'].max()) if not books['num_pages'].isna().all() else 1000,
            value=(0, 500),
            step=50
        )
    else:
        page_range = (0, 1000)

    # Create tabs
    tab1, tab2, tab3, tab4 = st.tabs(["🔍 Search & Recommend", "📊 Data Insights", "💭 Emotion Analysis", "📈 Statistics"])

    with tab1:
        st.header("Search and Recommendations")

        col1, col2 = st.columns([2, 1])

        with col1:
            # Semantic search
            st.subheader("🧠 Semantic Search")
            query = st.text_input(
                "Describe what kind of book you're looking for:",
                placeholder="e.g., A book to teach children about nature, science fiction adventure, romantic comedy"
            )

            if st.button("🔍 Search Books", type="primary"):
                if query and st.session_state.vector_db:
                    with st.spinner("Finding similar books..."):
                        recommendations = retrieve_semantic_recommendations(query, top_k=10)

                        if not recommendations.empty:
                            st.success(f"Found {len(recommendations)} recommendations!")
                            display_book_results(recommendations)
                        else:
                            st.warning("No recommendations found. Try a different search term.")
                elif not query:
                    st.warning("Please enter a search query.")
                else:
                    st.warning("Semantic search is not available. Vector database not initialized.")

        with col2:
            # Quick filters
            st.subheader("📚 Browse Books")

            # Apply filters
            filtered_books = books.copy()

            if selected_category != 'All' and 'simple_categories' in books.columns:
                filtered_books = filtered_books[filtered_books['simple_categories'] == selected_category]

            if 'average_rating' in books.columns:
                filtered_books = filtered_books[filtered_books['average_rating'] >= min_rating]

            if 'num_pages' in books.columns:
                filtered_books = filtered_books[
                    (filtered_books['num_pages'] >= page_range[0]) &
                    (filtered_books['num_pages'] <= page_range[1])
                ]

            st.info(f"📖 {len(filtered_books)} books match your filters")

            if st.button("🎲 Show Random Books"):
                random_books = filtered_books.sample(min(10, len(filtered_books)))
                display_book_results(random_books)

    with tab2:
        st.header("📊 Data Insights")

        col1, col2 = st.columns(2)

        with col1:
            # Category distribution
            if 'simple_categories' in books.columns:
                st.subheader("Book Categories Distribution")
                cat_counts = books['simple_categories'].value_counts()
                fig_cat = px.pie(
                    values=cat_counts.values,
                    names=cat_counts.index,
                    title="Distribution of Book Categories"
                )
                st.plotly_chart(fig_cat, use_container_width=True)

        with col2:
            # Rating distribution
            if 'average_rating' in books.columns:
                st.subheader("Rating Distribution")
                fig_rating = px.histogram(
                    books,
                    x='average_rating',
                    nbins=20,
                    title="Distribution of Book Ratings"
                )
                st.plotly_chart(fig_rating, use_container_width=True)

        # Correlation heatmap
        if all(col in books.columns for col in ['num_pages', 'average_rating']):
            st.subheader("Feature Correlations")
            numeric_cols = ['num_pages', 'average_rating']
            if 'age_of_book' in books.columns:
                numeric_cols.append('age_of_book')

            corr_matrix = books[numeric_cols].corr()
            fig_heatmap = px.imshow(
                corr_matrix,
                text_auto=True,
                aspect="auto",
                title="Feature Correlation Heatmap"
            )
            st.plotly_chart(fig_heatmap, use_container_width=True)

    with tab3:
        if any(col in books.columns for col in ['anger', 'joy', 'sadness', 'fear', 'surprise', 'disgust', 'neutral']):
            st.header("💭 Emotion Analysis")

            emotion_cols = [col for col in ['anger', 'joy', 'sadness', 'fear', 'surprise', 'disgust', 'neutral'] if col in books.columns]

            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Average Emotion Scores")
                avg_emotions = books[emotion_cols].mean().sort_values(ascending=False)
                fig_emotions = px.bar(
                    x=avg_emotions.values,
                    y=avg_emotions.index,
                    orientation='h',
                    title="Average Emotion Scores Across All Books"
                )
                st.plotly_chart(fig_emotions, use_container_width=True)

            with col2:
                st.subheader("Emotion Distribution")
                selected_emotion = st.selectbox("Select Emotion", emotion_cols)
                fig_emotion_dist = px.histogram(
                    books,
                    x=selected_emotion,
                    nbins=30,
                    title=f"Distribution of {selected_emotion.title()} Scores"
                )
                st.plotly_chart(fig_emotion_dist, use_container_width=True)

            # Books with highest emotion scores
            st.subheader("Books with Highest Emotion Scores")
            emotion_to_show = st.selectbox("Show books with highest:", emotion_cols, key="emotion_books")
            top_emotion_books = books.nlargest(5, emotion_to_show)
            display_book_results(top_emotion_books)
        else:
            st.header("💭 Emotion Analysis")
            st.info("Emotion analysis data not available. Run the emotion analysis pipeline first.")

    with tab4:
        st.header("📈 Dataset Statistics")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Total Books", len(books))

        with col2:
            if 'average_rating' in books.columns:
                avg_rating = books['average_rating'].mean()
                st.metric("Average Rating", f"{avg_rating:.2f}")

        with col3:
            if 'num_pages' in books.columns:
                avg_pages = books['num_pages'].mean()
                st.metric("Average Pages", f"{avg_pages:.0f}")

        # Detailed statistics
        st.subheader("Detailed Statistics")
        numeric_columns = books.select_dtypes(include=[np.number]).columns
        if len(numeric_columns) > 0:
            st.dataframe(books[numeric_columns].describe())

def display_book_results(book_df):
    """Display book results in a nice format"""
    if book_df.empty:
        st.warning("No books to display.")
        return

    for idx, book in book_df.iterrows():
        with st.container():
            col1, col2 = st.columns([1, 3])

            with col1:
                # Display book info
                st.write(f"**ISBN:** {book.get('isbn13', 'N/A')}")
                if 'average_rating' in book:
                    st.write(f"⭐ **Rating:** {book['average_rating']:.1f}")
                if 'num_pages' in book:
                    st.write(f"📄 **Pages:** {book['num_pages']}")
                if 'simple_categories' in book:
                    st.write(f"📂 **Category:** {book['simple_categories']}")

            with col2:
                title = book.get('title_and_subtitle', book.get('title', 'Unknown Title'))
                st.write(f"### {title}")

                description = book.get('description', 'No description available.')
                # Truncate description if too long
                if len(description) > 300:
                    description = description[:300] + "..."
                st.write(description)

        st.divider()

if __name__ == "__main__":
    main()
