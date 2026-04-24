import pandas as pd
import requests
import time

def fetch_posters():
    df = pd.read_csv('data/movies.csv')
    
    if 'poster_url' not in df.columns:
        df['poster_url'] = ''
        
    api_key = 'thewdb'
    
    for idx, row in df.iterrows():
        # Skip if we already have a poster
        if pd.notna(row.get('poster_url')) and str(row.get('poster_url')).startswith('http'):
            continue
            
        title = row['title']
        print(f"Fetching poster for: {title}")
        
        try:
            url = f"http://www.omdbapi.com/?apikey={api_key}&t={requests.utils.quote(title)}&y={row['year']}"
            resp = requests.get(url, timeout=5)
            data = resp.json()
            
            if data.get('Response') == 'True' and data.get('Poster') != 'N/A':
                df.at[idx, 'poster_url'] = data['Poster']
            else:
                # Fallback without year if first try failed
                url2 = f"http://www.omdbapi.com/?apikey={api_key}&t={requests.utils.quote(title)}"
                resp2 = requests.get(url2, timeout=5)
                data2 = resp2.json()
                if data2.get('Response') == 'True' and data2.get('Poster') != 'N/A':
                    df.at[idx, 'poster_url'] = data2['Poster']
                else:
                    df.at[idx, 'poster_url'] = 'https://via.placeholder.com/300x450/16181d/9ca3af?text=' + requests.utils.quote(title[:2].upper())
        except Exception as e:
            print(f"Error fetching {title}: {e}")
            df.at[idx, 'poster_url'] = 'https://via.placeholder.com/300x450/16181d/9ca3af?text=' + requests.utils.quote(title[:2].upper())
            
        time.sleep(0.05) # Be gentle on the free API
        
    df.to_csv('data/movies.csv', index=False)
    print("Done updating movies.csv with poster_urls!")

if __name__ == '__main__':
    fetch_posters()
