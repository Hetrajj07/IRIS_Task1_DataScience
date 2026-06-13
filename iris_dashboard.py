import base64

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

from predict_iris import load_model_assets, predict_iris


@st.cache_data
def load_data():
    return pd.read_csv('Iris.csv')


@st.cache_resource
def load_assets():
    return load_model_assets()


def make_download_link(file_path, label):
    with open(file_path, 'rb') as file_handle:
        encoded = base64.b64encode(file_handle.read()).decode()
    return f'<a href="data:application/octet-stream;base64,{encoded}" download="{file_path}">{label}</a>'


def main():
    st.set_page_config(page_title='Iris Classifier Dashboard', page_icon='🌸', layout='wide')

    df = load_data()
    model, scaler = load_assets()

    st.markdown(
        '''
        <style>
            .main {
                background: linear-gradient(180deg, #fff8f1 0%, #f4efe8 100%);
            }
            .block-container {
                padding-top: 2rem;
                padding-bottom: 2rem;
            }
            .hero {
                padding: 2rem;
                border-radius: 24px;
                background: linear-gradient(135deg, rgba(44, 62, 80, 0.98), rgba(127, 97, 159, 0.92));
                color: white;
                box-shadow: 0 18px 40px rgba(0, 0, 0, 0.15);
            }
            .section-card {
                background: rgba(255, 255, 255, 0.78);
                border-radius: 20px;
                padding: 1.2rem 1.2rem 0.8rem 1.2rem;
                box-shadow: 0 10px 30px rgba(0, 0, 0, 0.08);
                border: 1px solid rgba(255, 255, 255, 0.45);
            }
        </style>
        ''',
        unsafe_allow_html=True,
    )

    st.markdown(
        '''
        <div class="hero">
            <h1 style="margin-bottom: 0.25rem;">Iris Classifier Dashboard</h1>
            <p style="margin-bottom: 0; font-size: 1.05rem; opacity: 0.92;">Explore the dataset, test the model live, and share the results with one clean dashboard.</p>
        </div>
        ''',
        unsafe_allow_html=True,
    )

    st.write('')
    tab_overview, tab_predict, tab_visualize = st.tabs(['Overview', 'Predict', 'Visualize'])

    with tab_overview:
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric('Rows', f'{len(df)}')
        with col2:
            st.metric('Columns', f'{df.shape[1]}')
        with col3:
            st.metric('Species', f"{df['Species'].nunique()}")
        with col4:
            st.metric('Missing Values', f'{int(df.isnull().sum().sum())}')

        st.write('')
        left, right = st.columns([1.2, 1])
        with left:
            st.markdown('<div class="section-card">', unsafe_allow_html=True)
            st.subheader('Dataset snapshot')
            st.dataframe(df.head(12), width='stretch')
            st.markdown('</div>', unsafe_allow_html=True)
        with right:
            st.markdown('<div class="section-card">', unsafe_allow_html=True)
            st.subheader('Species balance')
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.countplot(data=df, x='Species', hue='Species', palette=['#2c3e50', '#b56576', '#e09f3e'], legend=False, ax=ax)
            ax.set_xlabel('')
            ax.set_ylabel('Count')
            ax.tick_params(axis='x', rotation=10)
            st.pyplot(fig, width='stretch')
            st.markdown('</div>', unsafe_allow_html=True)

        st.write('')
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader('Feature summary')
        st.dataframe(df.describe().T[['mean', 'std', 'min', 'max']], width='stretch')
        st.markdown('</div>', unsafe_allow_html=True)

    with tab_predict:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader('Interactive prediction')
        c1, c2 = st.columns(2)
        with c1:
            sepal_length = st.slider('Sepal length (cm)', 4.0, 8.0, 5.8, 0.1)
            sepal_width = st.slider('Sepal width (cm)', 2.0, 4.5, 3.0, 0.1)
        with c2:
            petal_length = st.slider('Petal length (cm)', 1.0, 7.0, 4.0, 0.1)
            petal_width = st.slider('Petal width (cm)', 0.1, 2.6, 1.2, 0.1)

        result = predict_iris(sepal_length, sepal_width, petal_length, petal_width, model=model, scaler=scaler)
        result_col1, result_col2, result_col3 = st.columns(3)
        with result_col1:
            st.metric('Predicted species', result['predicted_species'])
        with result_col2:
            st.metric('Confidence', f"{result['confidence']:.1%}")
        with result_col3:
            st.metric('Model classes', f'{len(model.classes_)}')

        st.progress(float(result['confidence']))
        st.write('Probability breakdown')
        probability_frame = pd.DataFrame(
            {'Species': list(result['all_probabilities'].keys()), 'Probability': list(result['all_probabilities'].values())}
        ).sort_values('Probability', ascending=False)
        st.bar_chart(probability_frame.set_index('Species'), width='stretch')
        st.markdown('</div>', unsafe_allow_html=True)

        st.write('')
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader('Try a few known samples')
        sample_rows = pd.DataFrame(
            [
                {'SepalLengthCm': 5.1, 'SepalWidthCm': 3.5, 'PetalLengthCm': 1.4, 'PetalWidthCm': 0.2, 'Species': 'Iris-setosa'},
                {'SepalLengthCm': 7.0, 'SepalWidthCm': 3.2, 'PetalLengthCm': 4.7, 'PetalWidthCm': 1.4, 'Species': 'Iris-versicolor'},
                {'SepalLengthCm': 6.3, 'SepalWidthCm': 3.3, 'PetalLengthCm': 6.0, 'PetalWidthCm': 2.5, 'Species': 'Iris-virginica'},
            ]
        )
        sample_rows['Prediction'] = sample_rows.apply(
            lambda row: predict_iris(
                row['SepalLengthCm'], row['SepalWidthCm'], row['PetalLengthCm'], row['PetalWidthCm'], model=model, scaler=scaler
            )['predicted_species'],
            axis=1,
        )
        st.dataframe(sample_rows, width='stretch')
        st.markdown('</div>', unsafe_allow_html=True)

    with tab_visualize:
        features = ['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']
        X = df[features]
        y = df['Species']
        _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        y_pred = model.predict(scaler.transform(X_test))
        cm = confusion_matrix(y_test, y_pred, labels=model.classes_)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown('<div class="section-card">', unsafe_allow_html=True)
            st.subheader('Confusion matrix')
            fig, ax = plt.subplots(figsize=(6, 4.5))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=model.classes_, yticklabels=model.classes_, ax=ax)
            ax.set_xlabel('Predicted')
            ax.set_ylabel('Actual')
            st.pyplot(fig, width='stretch')
            st.markdown('</div>', unsafe_allow_html=True)
        with col2:
            st.markdown('<div class="section-card">', unsafe_allow_html=True)
            st.subheader('Feature importance')
            importance_frame = pd.DataFrame({'Feature': features, 'Importance': model.feature_importances_}).sort_values(
                'Importance', ascending=True
            )
            fig, ax = plt.subplots(figsize=(6, 4.5))
            ax.barh(importance_frame['Feature'], importance_frame['Importance'], color='#2c3e50')
            ax.set_xlabel('Importance')
            st.pyplot(fig, width='stretch')
            st.markdown('</div>', unsafe_allow_html=True)

        st.write('')
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader('Feature relationships')
        pairplot = sns.pairplot(df, hue='Species', corner=True, palette=['#2c3e50', '#b56576', '#e09f3e'])
        st.pyplot(pairplot.fig, width='stretch')
        st.markdown('</div>', unsafe_allow_html=True)

    st.write('')
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader('Share this dashboard')
    st.markdown('Run `streamlit run iris_dashboard.py` locally, or deploy the app to Streamlit Community Cloud for a public link.')
    st.markdown(make_download_link('iris_classification_results.png', 'Download the saved results image'), unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)


if __name__ == '__main__':
    main()
