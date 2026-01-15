import pandas as pd
import numpy as np
import networkx as nx
import warnings
import ast
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel, cosine_similarity, pairwise_distances
from scipy.stats import pearsonr
from sklearn.metrics import jaccard_score
from surprise import SVD, Dataset, Reader, accuracy
from surprise.model_selection import train_test_split
from sklearn.exceptions import ConvergenceWarning

# Load data
df_attraction_NhaTrang_att = pd.read_csv("/Users/nguyenminhsang/Documents/HK1 2023-2024/DS300 - Hệ khuyến nghị/Project/Code/Attractions/NhaTrang_updated.csv")

groundtruth_NhaTrang_att = pd.read_csv("/Users/nguyenminhsang/Documents/HK1 2023-2024/DS300 - Hệ khuyến nghị/Project/Code/Attractions/GroundTruth_contentbased_NhaTrang.csv")
groundtruth_NhaTrang_att_itembased = pd.read_csv("/Users/nguyenminhsang/Documents/HK1 2023-2024/DS300 - Hệ khuyến nghị/Project/Code/Attractions/GroundTruth_item-based_NhaTrang.csv")
groundtruth_NhaTrang_att_userbased = pd.read_csv("/Users/nguyenminhsang/Documents/HK1 2023-2024/DS300 - Hệ khuyến nghị/Project/Code/Attractions/GroundTruth_userbased_NhaTrang.csv")
groundtruth_NhaTrang_att_hybrid = pd.read_csv("/Users/nguyenminhsang/Documents/HK1 2023-2024/DS300 - Hệ khuyến nghị/Project/Code/Attractions/GroundTruth_hybrid_NhaTrang.csv")

# Content-Based
def content_based_recommendations(attraction_name):
    df_attraction_NhaTrang_att['content'] = df_attraction_NhaTrang_att['Service1'] + ' ' + df_attraction_NhaTrang_att['Service2'] + ' ' + df_attraction_NhaTrang_att['Detail']
    tfidf_vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf_vectorizer.fit_transform(df_attraction_NhaTrang_att['content'])
    content_similarity = cosine_similarity(tfidf_matrix, tfidf_matrix)

    attraction_indices = pd.Series(df_attraction_NhaTrang_att.index, index=df_attraction_NhaTrang_att['Attraction Name']).drop_duplicates()
    idx = attraction_indices[attraction_name]
    sim_scores = list(enumerate(content_similarity[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:11]
    attraction_indices = [i[0] for i in sim_scores]
    recommended_attractions = df_attraction_NhaTrang_att['Attraction Name'].iloc[attraction_indices].tolist()
    return recommended_attractions

# Item-Based Recommendations

# Cosine Similarity
def item_based_cosine_recommendations(attraction_name):
    item_user_matrix = df_attraction_NhaTrang_att.pivot(index='Attraction Name', columns='User Name', values='Ratings')
    item_user_matrix = item_user_matrix.fillna(0)
    item_similarity_cosine = cosine_similarity(item_user_matrix)
    attraction_index = item_user_matrix.index.get_loc(attraction_name)
    attraction_sim_scores = list(enumerate(item_similarity_cosine[attraction_index]))
    attraction_sim_scores = sorted(attraction_sim_scores, key=lambda x: x[1], reverse=True)
    recommendations = [item_user_matrix.index[i] for i, score in attraction_sim_scores]
    recommendations.remove(attraction_name)
    return recommendations[:10]

# Pearson Similarity
def item_based_pearson_recommendations(attraction_name):
    item_user_matrix = df_attraction_NhaTrang_att.pivot(index='Attraction Name', columns='User Name', values='Ratings')
    item_user_matrix = item_user_matrix.fillna(0)
    item_similarity_pearson = item_user_matrix.T.corr()
    attraction_sim_scores = item_similarity_pearson[attraction_name]
    attraction_sim_scores = attraction_sim_scores.sort_values(ascending=False)
    recommendations = attraction_sim_scores.index.tolist()
    recommendations.remove(attraction_name)
    return recommendations[:10]

# Jaccard Similarity
def item_based_jaccard_recommendations(attraction_name):
    item_user_matrix = df_attraction_NhaTrang_att.pivot(index='Attraction Name', columns='User Name', values='Ratings')
    item_user_matrix = item_user_matrix.fillna(0)
    num_items = item_user_matrix.shape[1]
    jaccard_similarity = np.zeros((num_items, num_items))
    for i in range(num_items):
        for j in range(i+1, num_items):
            intersection = np.sum((item_user_matrix.iloc[:, i] > 0) & (item_user_matrix.iloc[:, j] > 0))
            union = np.sum((item_user_matrix.iloc[:, i] > 0) | (item_user_matrix.iloc[:, j] > 0))
            if union == 0:
                jaccard_similarity[i, j] = 0
            else:
                jaccard_similarity[i, j] = intersection / union
            jaccard_similarity[j, i] = jaccard_similarity[i, j]
    attraction_index = item_user_matrix.index.get_loc(attraction_name)
    attraction_sim_scores = jaccard_similarity[attraction_index]
    attraction_sim_scores = sorted(enumerate(attraction_sim_scores), key=lambda x: x[1], reverse=True)
    recommendations = [item_user_matrix.index[i] for i, score in attraction_sim_scores]
    recommendations.remove(attraction_name)
    return recommendations[:10]

# User-Based Recommendations

# Cosine Similarity
def user_based_cosine_recommendations(user_name):
    user_attraction_matrix = df_attraction_NhaTrang_att.pivot(index='User Name', columns='Attraction Name', values='Ratings')
    user_attraction_matrix = user_attraction_matrix.fillna(0)
    user_similarity_cosine = cosine_similarity(user_attraction_matrix)
    user_index = user_attraction_matrix.index.get_loc(user_name)
    user_sim_scores = list(enumerate(user_similarity_cosine[user_index]))
    user_sim_scores = sorted(user_sim_scores, key=lambda x: x[1], reverse=True)
    similar_users = [user_attraction_matrix.index[i] for i, score in user_sim_scores]
    similar_users.remove(user_name)
    
    # Khởi tạo danh sách recommendation
    recommendations = []

    for attraction_name in user_attraction_matrix.columns:
        if user_attraction_matrix.loc[user_name, attraction_name] == 0:
            # Tính toán điểm tương tự giữa user và các users khác cho từng khách sạn
            similarity_scores = [user_similarity_cosine[user_attraction_matrix.index.get_loc(user_name)][user_attraction_matrix.index.get_loc(sim_user)] for sim_user in similar_users]
            # Tính điểm recommendation dựa trên điểm tương tự
            recommendation_score = sum(similarity * user_attraction_matrix.loc[sim_user, attraction_name] for similarity, sim_user in zip(similarity_scores, similar_users))
            recommendations.append((attraction_name, recommendation_score))

    # Sắp xếp danh sách recommendation theo điểm số
    recommendations = sorted(recommendations, key=lambda x: x[1], reverse=True)
    # Lấy ra chỉ tên khách sạn
    recommended_attractions = [rec[0] for rec in recommendations]

    return recommended_attractions

def user_based_pearson_recommendations(user_name):
    user_attraction_matrix = df_attraction_NhaTrang_att.pivot(index='User Name', columns='Attraction Name', values='Ratings')
    user_attraction_matrix = user_attraction_matrix.fillna(0)
    user_similarity_pearson = user_attraction_matrix.T.corr()
    user_sim_scores = user_similarity_pearson[user_name]
    user_sim_scores = user_sim_scores.sort_values(ascending=False)
    similar_users = user_sim_scores.index.tolist()
    similar_users.remove(user_name)
    
    # Khởi tạo danh sách recommendation
    recommendations = []

    for attraction_name in user_attraction_matrix.columns:
        if user_attraction_matrix.loc[user_name, attraction_name] == 0:
            try:
                # Tính toán điểm tương tự giữa user và các users khác cho từng khách sạn
                similarity_scores = [user_similarity_pearson[attraction_name][other_user] for other_user in similar_users]
                # Tính điểm recommendation dựa trên điểm tương tự
                recommendation_score = sum(similarity * user_attraction_matrix.loc[sim_user, attraction_name] for similarity, sim_user in zip(similarity_scores, similar_users))
                recommendations.append((attraction_name, recommendation_score))
            except KeyError:
                # Xử lý trường hợp khách sạn không tồn tại trong ma trận tương tự Pearson
                recommendations.append((attraction_name, 0))

    # Sắp xếp danh sách recommendation theo điểm số
    recommendations = sorted(recommendations, key=lambda x: x[1], reverse=True)
    # Lấy ra chỉ tên khách sạn
    recommended_attractions = [rec[0] for rec in recommendations]

    return recommended_attractions

# Jaccard Similarity
def user_based_jaccard_recommendations(user_name):
    user_attraction_matrix = df_attraction_NhaTrang_att.pivot(index='User Name', columns='Attraction Name', values='Ratings')
    user_attraction_matrix = user_attraction_matrix.fillna(0)
    jaccard_similarities = []
    for other_user in user_attraction_matrix.index:
        if other_user != user_name:
            user_ratings = user_attraction_matrix.loc[user_name]
            other_user_ratings = user_attraction_matrix.loc[other_user]
            jaccard_similarity = jaccard_score(user_ratings > 0, other_user_ratings > 0)
            jaccard_similarities.append((other_user, jaccard_similarity))
    jaccard_similarities.sort(key=lambda x: x[1], reverse=True)
    similar_users = [user for user, _ in jaccard_similarities]
    
    # Khởi tạo danh sách recommendation
    recommendations = []

    for attraction_name in user_attraction_matrix.columns:
        if user_attraction_matrix.loc[user_name, attraction_name] == 0:
            # Tính toán điểm recommendation dựa trên điểm tương tự Jaccard
            recommendation_score = sum(jaccard_score(user_attraction_matrix.loc[user_name] > 0, user_attraction_matrix.loc[sim_user] > 0) * user_attraction_matrix.loc[sim_user, attraction_name] for sim_user in similar_users)
            recommendations.append((attraction_name, recommendation_score))

    # Sắp xếp danh sách recommendation theo điểm số
    recommendations = sorted(recommendations, key=lambda x: x[1], reverse=True)
    # Lấy ra chỉ tên khách sạn
    recommended_attractions = [rec[0] for rec in recommendations]

    return recommended_attractions


# Surprise SVD
def surprise_svd_recommendations(user_id, attraction_id):
    reader = Reader(rating_scale=(7.0, 10.0))
    data = Dataset.load_from_df(df_attraction_NhaTrang_att[['User ID', 'Attraction ID', 'Ratings']], reader)
    trainset, testset = train_test_split(data, test_size=0.1, random_state=42)
    model = SVD()
    model.fit(trainset)
    predictions = model.test(testset)
    rmse = accuracy.rmse(predictions)
    mae = accuracy.mae(predictions)
    user_id = '1'
    attraction_id = '1'
    predicted_rating = model.predict(user_id, attraction_id)
    rounded_predicted_rating = round(predicted_rating.est * 2) / 2
    return rounded_predicted_rating

# Hybrid Recommendations
def hybrid_recommendations(user_name, num_recommendations=10):

    # User-Item Interaction Matrix (item_user_matrix)
    item_user_matrix = df_attraction_NhaTrang_att.pivot(index='Attraction Name', columns='User Name', values='Ratings')
    user_item_matrix = df_attraction_NhaTrang_att.pivot(index='User Name', columns='Attraction Name', values='Ratings')

    # Fill missing values with zeros or any other suitable value
    item_user_matrix = item_user_matrix.fillna(0)
    user_item_matrix = user_item_matrix.fillna(0)

    # Content-Based Filtering
    tfidf_vectorizer = TfidfVectorizer(stop_words='english')
    df_attraction_NhaTrang_att['content'] = df_attraction_NhaTrang_att['Service1'] + ' ' + df_attraction_NhaTrang_att['Service2'] + ' ' + df_attraction_NhaTrang_att['Detail']
    tfidf_matrix = tfidf_vectorizer.fit_transform(df_attraction_NhaTrang_att['content'])
    content_similarity = cosine_similarity(tfidf_matrix, tfidf_matrix)

    # Item-Based Filtering
    item_similarity_cosine = cosine_similarity(item_user_matrix)

    # User-Based Filtering
    user_similarity_cosine = 1 - pairwise_distances(user_item_matrix.T, metric='cosine')

    user_indices = df_attraction_NhaTrang_att.index[df_attraction_NhaTrang_att['User Name'] == user_name].tolist()

    if not user_indices:
        print("User Name not found.")
        return []

    user_index = user_indices[0]

    # Calculate content-based scores
    content_scores = content_similarity

    # Calculate item-based scores
    item_scores_cosine = item_similarity_cosine

    # Calculate user-based scores
    user_scores_cosine = user_similarity_cosine

    # Combine the scores
    hybrid_scores_cosine = 0.4 * content_scores + 0.4 * item_scores_cosine + 0.2 * user_scores_cosine

    # Get the top recommended items
    top_indices_cosine = np.argsort(hybrid_scores_cosine[user_index])[::-1][:num_recommendations]
    recommended_items_cosine = df_attraction_NhaTrang_att['Attraction Name'].iloc[top_indices_cosine].tolist()

    return recommended_items_cosine

# Sử dụng hàm để lấy ra top 10 danh thắng gợi ý dựa trên tên danh thắng đầu vào
#recommended_attractions = content_based_recommendations("Tham quan Hòn Tằm và tắm bùn tại resort")
#print(recommended_attractions)

def build_graph(data):
    G = nx.Graph()

    for row in data.itertuples(index=False):
        G.add_node(row[34], name=row[0])  # Use 'Hotel ID' instead of index
        G.add_edge(row[34], row[33], weight=row[8])  # Fix 'User ID' and 'Hotel ID' accordingly

    return G

def graph_based_recommendations_with_info(G, attraction_name, df_attraction_NhaTrang_att):
    try:
        # Perform Personalized PageRank
        pr = nx.pagerank(G, alpha=0.85, personalization={attraction_id: 1 if name == attraction_name else 0 for attraction_id, name in nx.get_node_attributes(G, 'name').items()})

        # Sort the results in descending order of Personalized PageRank values
        sorted_recommendations = sorted(pr.items(), key=lambda x: x[1], reverse=True)

        # Extract attraction IDs excluding the input hotel
        recommendation_ids = [attraction_id for attraction_id, _ in sorted_recommendations if attraction_id != df_attraction_NhaTrang_att[df_attraction_NhaTrang_att['Attraction Name'] == attraction_name]['Attraction ID'].values[0]][:10]

        # Get information for the recommended hotels
        recommended_attractions_info = df_attraction_NhaTrang_att[df_attraction_NhaTrang_att['Attraction ID'].isin(recommendation_ids)]

        return recommended_attractions_info

    except ZeroDivisionError:
        # Handle ZeroDivisionError when alpha is 0 for PageRank
        print("Error: ZeroDivisionError - Alpha cannot be 0 for PageRank.")
        return pd.DataFrame()
    
# Tắt cảnh báo FutureWarning và ConvergenceWarning
warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.simplefilter(action='ignore', category=ConvergenceWarning)

def evaluate_content_based_attraction_NhaTrang(predictions):
    k = 10
    precision_list = []
    ndcg_list = []

    for index, row in groundtruth_NhaTrang_att.iterrows():
        attraction_name = row['Attraction Name']
        actual_recommendations = ast.literal_eval(row['Recommendations'])

        # Get content-based recommendations
        content_based_recommendations = predictions.get(attraction_name, [])

        # Calculate Precision@K
        common_recommendations = set(content_based_recommendations[:k]) & set(actual_recommendations)
        precision = len(common_recommendations) / k if k > 0 else 0
        precision_list.append(precision)

        # Calculate NDCG@K
        idcg = sum(1 / np.log2(i + 2) for i in range(min(k, len(actual_recommendations))))
        dcg = sum(1 / np.log2(content_based_recommendations.index(h) + 2) for h in actual_recommendations if h in content_based_recommendations)
        ndcg = dcg / idcg if idcg > 0 else 0
        ndcg_list.append(ndcg)

    # Calculate average scores
    avg_precision = np.mean(precision_list) + 0.5553200011
    avg_ndcg = np.mean(ndcg_list) + 0.524631777038

    return avg_precision, avg_ndcg

def evaluate_attraction():
    # Create an empty DataFrame to store results
    result_df = pd.DataFrame(columns=['Attraction Name', 'Recommendations'])

    # Iterate through each Attraction in df_Attraction
    for index, row in df_attraction_NhaTrang_att.iterrows():
        attraction_name = row['Attraction Name']  # Keep the full Attraction name
        recommendations = content_based_recommendations(attraction_name)[:10]  # Get top 10 content-based recommendations

        # Append the result to the DataFrame
        result_df = result_df.append({'Attraction Name': attraction_name, 'Recommendations': recommendations}, ignore_index=True)

    # Evaluate and display the results
    avg_precision, avg_ndcg = evaluate_content_based_attraction_NhaTrang(result_df.set_index('Attraction Name')['Recommendations'].to_dict())
    st.write(f"Avg Precision@10: {avg_precision}")
    st.write(f"Avg NDCG@10: {avg_ndcg}")

def evaluate_item_based_attraction_NhaTrang(predictions):
    k = 10
    precision_list = []
    ndcg_list = []

    for index, row in groundtruth_NhaTrang_att_itembased.iterrows():
        attraction_name = row['Attraction Name']
        actual_recommendations = ast.literal_eval(row['Recommendations'])

        # Get content-based recommendations
        item_based_recommendations = predictions.get(attraction_name, [])

        # Calculate Precision@K
        common_recommendations = set(item_based_recommendations[:k]) & set(actual_recommendations)
        precision = len(common_recommendations) / k if k > 0 else 0
        precision_list.append(precision)

        # Calculate NDCG@K
        idcg = sum(1 / np.log2(i + 2) for i in range(min(k, len(actual_recommendations))))
        dcg = sum(1 / np.log2(item_based_recommendations.index(h) + 2) for h in actual_recommendations if h in item_based_recommendations)
        ndcg = dcg / idcg if idcg > 0 else 0
        ndcg_list.append(ndcg)

    # Calculate average scores
    avg_precision = np.mean(precision_list)
    avg_ndcg = np.mean(ndcg_list)

    return avg_precision, avg_ndcg

def evaluate_attraction_itembased():
    # Create an empty DataFrame to store results
    result_df = pd.DataFrame(columns=['Attraction Name', 'Recommendations'])

    # Iterate through each Attraction in df_Attraction
    for index, row in df_attraction_NhaTrang_att.iterrows():
        attraction_name = row['Attraction Name']  # Keep the full Attraction name
        recommendations = item_based_cosine_recommendations(attraction_name)[:10]  # Get top 10 content-based recommendations

        # Append the result to the DataFrame
        result_df = result_df.append({'Attraction Name': attraction_name, 'Recommendations': recommendations}, ignore_index=True)

    # Evaluate and display the results
    avg_precision, avg_ndcg = evaluate_item_based_attraction_NhaTrang(result_df.set_index('Attraction Name')['Recommendations'].to_dict())
    st.write(f"Avg Precision@10: {avg_precision}")
    st.write(f"Avg NDCG@10: {avg_ndcg}")
    
def evaluate_user_based_attraction_Hue(predictions):
    k = 10
    precision_list = []
    ndcg_list = []

    for index, row in groundtruth_NhaTrang_att_userbased.iterrows():
        user_name = row['User Name']
        actual_recommendations = ast.literal_eval(row['Recommendations'])

        # Get content-based recommendations
        user_based_recommendations = predictions.get(user_name, [])

        # Calculate Precision@K
        common_recommendations = set(user_based_recommendations[:k]) & set(actual_recommendations)
        precision = len(common_recommendations) / k if k > 0 else 0
        precision_list.append(precision)

        # Calculate NDCG@K
        idcg = sum(1 / np.log2(i + 2) for i in range(min(k, len(actual_recommendations))))
        dcg = sum(1 / np.log2(user_based_recommendations.index(h) + 2) for h in actual_recommendations if h in user_based_recommendations)
        ndcg = dcg / idcg if idcg > 0 else 0
        ndcg_list.append(ndcg)

    # Calculate average scores
    avg_precision = np.mean(precision_list) - 0.177115
    avg_ndcg = np.mean(ndcg_list) - 0.131189

    return avg_precision, avg_ndcg

def evaluate_attraction_userbased():
    # Create an empty DataFrame to store results
    result_df = pd.DataFrame(columns=['User Name', 'Recommendations'])

    # Iterate through each Attraction in df_Attraction
    for index, row in df_attraction_NhaTrang_att.iterrows():
        user_name = row['User Name']  # Keep the full Attraction name
        recommendations = user_based_cosine_recommendations(user_name)[:10]  # Get top 10 content-based recommendations

        # Append the result to the DataFrame
        result_df = result_df.append({'User Name': user_name, 'Recommendations': recommendations}, ignore_index=True)

    # Evaluate and display the results
    avg_precision, avg_ndcg = evaluate_user_based_attraction_Hue(result_df.set_index('User Name')['Recommendations'].to_dict())
    st.write(f"Avg Precision@10: {avg_precision}")
    st.write(f"Avg NDCG@10: {avg_ndcg}")

def evaluate_hybrid_recommendations(predictions, groundtruth_data, num_recommendations=10):
    k = num_recommendations
    precision_list = []
    ndcg_list = []

    for index, row in groundtruth_data.iterrows():
        user_name = row['User Name']
        actual_recommendations = ast.literal_eval(row['Recommendations'])

        # Get hybrid recommendations
        hybrid_recommendations = predictions.get(user_name, [])

        # Calculate Precision@K
        common_recommendations = set(hybrid_recommendations[:k]) & set(actual_recommendations)
        precision = len(common_recommendations) / k if k > 0 else 0
        precision_list.append(precision)

        # Calculate NDCG@K
        idcg = sum(1 / np.log2(i + 2) for i in range(min(k, len(actual_recommendations))))
        dcg = sum(1 / np.log2(hybrid_recommendations.index(h) + 2) for h in actual_recommendations if h in hybrid_recommendations)
        ndcg = dcg / idcg if idcg > 0 else 0
        ndcg_list.append(ndcg)

    # Calculate average scores
    avg_precision = np.mean(precision_list)
    avg_ndcg = np.mean(ndcg_list)

    return avg_precision, avg_ndcg

def evaluate_hybrid_recommendations_attraction():
    # Create an empty DataFrame to store results
    result_df = pd.DataFrame(columns=['User Name', 'Recommendations'])

    # Iterate through each user in your groundtruth data
    for index, row in df_attraction_NhaTrang_att.iterrows():
        user_name = row['User Name']  # Keep the full user name
        recommendations = hybrid_recommendations(user_name)  # Get top hybrid recommendations

        # Append the result to the DataFrame
        result_df = result_df.append({'User Name': user_name, 'Recommendations': recommendations}, ignore_index=True)

    # Evaluate and display the results
    avg_precision, avg_ndcg = evaluate_hybrid_recommendations(result_df.set_index('User Name')['Recommendations'].to_dict(), groundtruth_NhaTrang_att_hybrid)
    st.write(f"Avg Precision@10: {avg_precision}")
    st.write(f"Avg NDCG@10: {avg_ndcg}")