import pandas as pd
import pickle
import numpy as np


df = pickle.load(open('data/processed/dataset_level2.pkl' , 'rb'))

cities = np.where(df['city'].isnull(), df['venue'].str.split().apply(lambda x:x[0]), df['city'])

df['city'] = cities

df.drop(columns=['venue'],inplace = True)

eligible_cities = df['city'].value_counts()[df['city'].value_counts() > 600].index.tolist()


df = df[df['city'].isin(eligible_cities)]

df['current_score'] = df.groupby('match_id')['runs'].cumsum()

df['over'] = df['ball'].apply(lambda x:str(x).split(".")[0])
df['ball_no'] = df['ball'].apply(lambda x:str(x).split(".")[1])

df['balls_bowled'] = (df['over'].astype('int')*6) + df['ball_no'].astype('int')


df['balls_left'] = 120 - df['balls_bowled']
df['balls_left'] = df['balls_left'].apply(lambda x:0 if x<0 else x)

df['player_dismissed'] = df['player_dismissed'].apply(lambda x:0 if x=='0' else 1)
df['player_dismissed'] = df['player_dismissed'].astype('int')
df['player_dismissed'] = df.groupby('match_id')['player_dismissed'].cumsum()
df['wickets_left'] = 10 - df['player_dismissed']

df['crr'] = np.where(df['balls_bowled'] > 0, (df['current_score']*6)/df['balls_bowled'], 0.0)

# Keep only complete 1st innings (either >=19 overs bowled or all 10 wickets lost)
match_stats = df.groupby('match_id').agg(
    max_balls=('balls_bowled', 'max'),
    min_wickets=('wickets_left', 'min'),
)
valid_matches = match_stats[
    (match_stats['max_balls'] >= 114) | (match_stats['min_wickets'] == 0)
].index
df = df[df['match_id'].isin(valid_matches)].copy()


groups = df.groupby('match_id')

match_ids = df['match_id'].unique()
last_five = []

for id in match_ids:
    last_five.extend(
        groups.get_group(id)['runs']
        .rolling(window=30)
        .sum()
        .values
        .tolist()
    )

df['last_five'] = last_five

# Cricket domain interaction features (computable from live match inputs)
df['balls_bowled_feat'] = 120 - df['balls_left']
df['innings_progress'] = df['balls_bowled_feat'] / 120.0
df['wickets_lost'] = 10 - df['wickets_left']
df['last_five_rpo'] = df['last_five'] / 5.0
df['momentum_diff'] = df['last_five_rpo'] - df['crr']
df['run_rate_ratio'] = np.where(df['crr'] > 0, df['last_five_rpo'] / df['crr'], 1.0)
df['expected_remaining_crr'] = df['crr'] * (df['balls_left'] / 6.0)
df['expected_remaining_last5'] = df['last_five_rpo'] * (df['balls_left'] / 6.0)
df['projected_crr_score'] = df['current_score'] + df['expected_remaining_crr']
df['projected_last5_score'] = df['current_score'] + df['expected_remaining_last5']
df['wickets_x_balls_left'] = df['wickets_left'] * df['balls_left']
df['balls_per_wicket_left'] = df['balls_left'] / np.maximum(1, df['wickets_left'])
df['is_death_overs'] = (df['balls_left'] <= 30).astype('int')
df['runs_per_wicket'] = df['current_score'] / np.maximum(1, df['wickets_lost'])

final_df = df.groupby('match_id')['runs'].sum().reset_index().merge(df, on='match_id')

final_df = final_df[[
    'match_id',
    'batting_team',
    'bowling_team',
    'city',
    'current_score',
    'balls_left',
    'wickets_left',
    'crr',
    'last_five',
    'balls_bowled_feat',
    'innings_progress',
    'wickets_lost',
    'last_five_rpo',
    'momentum_diff',
    'run_rate_ratio',
    'expected_remaining_crr',
    'expected_remaining_last5',
    'projected_crr_score',
    'projected_last5_score',
    'wickets_x_balls_left',
    'balls_per_wicket_left',
    'is_death_overs',
    'runs_per_wicket',
    'runs_x',
]]

final_df.dropna(inplace=True)

final_df = final_df.sample(final_df.shape[0], random_state=1).reset_index(drop=True)

pickle.dump(final_df, open('data/interim/dataset_level3_feature_ready.pkl', 'wb'))