import pandas as pd
import re
from difflib import SequenceMatcher

def clean_well_name(name):
    """
    Clean and standardize well names for better matching
    """
    if pd.isna(name):
        return ""
    
    name = str(name).upper().strip()
    # Remove special characters but keep spaces, numbers, and letters
    name = re.sub(r'[^A-Z0-9\s]', ' ', name)
    # Replace multiple spaces with single space
    name = re.sub(r'\s+', ' ', name).strip()
    return name

def extract_base_well_name(full_well_name):
    """
    Extract the base well name from complex well names
    Examples:
    "BELGIAN BLUE 28/21 STATE COM 508H (B2PA)" -> "BELGIAN BLUE STATE COM"
    "BANDIT STATE #004" -> "BANDIT STATE"
    """
    clean_name = clean_well_name(full_well_name)
    
    # Remove common patterns
    # Remove well numbers like #001, #004, etc.
    clean_name = re.sub(r'#\d+', '', clean_name)
    # Remove patterns like 28/21, 508H, (B2PA)
    clean_name = re.sub(r'\d+/\d+', '', clean_name)
    clean_name = re.sub(r'\d+H', '', clean_name)
    clean_name = re.sub(r'\([^)]*\)', '', clean_name)
    # Remove standalone numbers at the end
    clean_name = re.sub(r'\s+\d+\s*$', '', clean_name)
    
    # Clean up multiple spaces
    clean_name = re.sub(r'\s+', ' ', clean_name).strip()
    
    return clean_name

def similarity_score(a, b):
    """
    Calculate similarity between two strings using SequenceMatcher
    """
    return SequenceMatcher(None, a, b).ratio() * 100

def token_similarity(a, b):
    """
    Calculate similarity based on common tokens (words)
    """
    tokens_a = set(a.split())
    tokens_b = set(b.split())
    
    if not tokens_a or not tokens_b:
        return 0
    
    common_tokens = tokens_a.intersection(tokens_b)
    total_tokens = tokens_a.union(tokens_b)
    
    return (len(common_tokens) / len(total_tokens)) * 100

def merge_well_data_csv(revenue_file, api_file, output_file="merged_wells.csv"):
    """
    Main function to merge well data from CSV files
    """
    print("Loading CSV files...")
    
    # Load the CSV files
    try:
        revenue_df = pd.read_csv(revenue_file)
        api_df = pd.read_csv(api_file)
    except Exception as e:
        print(f"Error loading files: {e}")
        return False
    
    print(f"Revenue file: {len(revenue_df)} records")
    print(f"API file: {len(api_df)} records")
    print(f"Revenue columns: {list(revenue_df.columns)}")
    print(f"API columns: {list(api_df.columns)}")
    
    # Show sample data
    print("\nSample Revenue data:")
    print(revenue_df[['Well', 'Type Desc', 'Operator', 'Well Product']].head(3))
    
    print("\nSample API data:")
    print(api_df[['API', 'Well Name', 'Well Number', 'Operator']].head(3))
    
    # Prepare data for matching
    print("\nPreparing data for matching...")
    
    # For Revenue data: Create well identifier combining Well + Well Number if exists
    revenue_df['well_full_name'] = revenue_df['Well'].astype(str)
    revenue_df['well_clean'] = revenue_df['well_full_name'].apply(clean_well_name)
    revenue_df['well_base'] = revenue_df['well_full_name'].apply(extract_base_well_name)
    
    # For API data: Combine Well Name + Well Number for complete well identifier
    api_df['well_full_name'] = api_df['Well Name'].astype(str) + ' ' + api_df['Well Number'].astype(str)
    api_df['well_clean'] = api_df['well_full_name'].apply(clean_well_name)
    api_df['well_base'] = api_df['Well Name'].apply(extract_base_well_name)
    
    print("\nStarting matching process...")
    
    # Initialize result columns
    revenue_df['matched_api_number'] = ''
    revenue_df['matched_api_well'] = ''
    revenue_df['match_confidence'] = 0
    revenue_df['match_method'] = ''
    revenue_df['matched_operator'] = ''
    
    matches_found = 0
    match_details = []
    
    # Group revenue data by unique wells to avoid processing duplicates
    unique_wells = revenue_df.drop_duplicates(subset=['Well'])
    
    print(f"Processing {len(unique_wells)} unique wells from revenue data...")
    
    for idx, revenue_row in unique_wells.iterrows():
        revenue_well_full = revenue_row['well_clean']
        revenue_well_base = revenue_row['well_base']
        revenue_operator = clean_well_name(str(revenue_row['Operator']))
        
        best_match_idx = None
        best_score = 0
        best_method = ""
        
        for api_idx, api_row in api_df.iterrows():
            api_well_full = api_row['well_clean']
            api_well_base = api_row['well_base']
            api_operator = clean_well_name(str(api_row['Operator']))
            
            # Method 1: Full well name similarity
            full_score = similarity_score(revenue_well_full, api_well_full)
            
            # Method 2: Base well name similarity (more likely to match)
            base_score = similarity_score(revenue_well_base, api_well_base)
            
            # Method 3: Token-based similarity
            token_score = token_similarity(revenue_well_base, api_well_base)
            
            # Method 4: Operator similarity (bonus points)
            operator_score = similarity_score(revenue_operator, api_operator)
            
            # Calculate weighted score
            # Base name is most important, then tokens, then operator match
            weighted_score = (base_score * 0.6 + token_score * 0.3 + operator_score * 0.1)
            
            # Determine best method
            scores = [
                (full_score, "Full Name"),
                (base_score, "Base Name"),
                (token_score, "Token Match"),
                (weighted_score, "Weighted")
            ]
            current_score, method = max(scores, key=lambda x: x[0])
            
            if current_score > best_score:
                best_score = current_score
                best_match_idx = api_idx
                best_method = method
        
        # If we found a good match (threshold of 50% for initial matching)
        if best_score >= 50:
            best_match = api_df.iloc[best_match_idx]
            
            # Update all rows in revenue_df that have the same well name
            well_mask = revenue_df['Well'] == revenue_row['Well']
            revenue_df.loc[well_mask, 'matched_api_number'] = best_match['API']
            revenue_df.loc[well_mask, 'matched_api_well'] = best_match['Well Name']
            revenue_df.loc[well_mask, 'match_confidence'] = round(best_score, 2)
            revenue_df.loc[well_mask, 'match_method'] = best_method
            revenue_df.loc[well_mask, 'matched_operator'] = best_match['Operator']
            
            matches_found += 1
            
            match_details.append({
                'Revenue_Well': revenue_row['Well'],
                'Revenue_Operator': revenue_row['Operator'],
                'API_Number': best_match['API'],
                'API_Well': best_match['Well Name'],
                'API_Operator': best_match['Operator'],
                'Confidence': round(best_score, 2),
                'Method': best_method
            })
            
            print(f"Match {matches_found}: {revenue_row['Well'][:50]}... -> {best_match['API']} ({best_score:.1f}%)")
    
    # Calculate statistics
    total_unique_wells = len(unique_wells)
    match_rate = (matches_found / total_unique_wells) * 100 if total_unique_wells > 0 else 0
    
    print(f"\nMatching complete:")
    print(f"Total unique revenue wells: {total_unique_wells}")
    print(f"Total revenue records: {len(revenue_df)}")
    print(f"Unique wells matched: {matches_found}")
    print(f"Match rate: {match_rate:.1f}%")
    
    # Count how many revenue records now have API numbers
    matched_records = len(revenue_df[revenue_df['matched_api_number'] != ''])
    print(f"Total revenue records with API numbers: {matched_records}")
    print(f"Record-level match rate: {(matched_records/len(revenue_df)*100):.1f}%")
    
    # Create summary statistics
    summary_stats = {
        'Total_Revenue_Records': len(revenue_df),
        'Total_Unique_Wells': total_unique_wells,
        'Total_API_Records': len(api_df),
        'Unique_Wells_Matched': matches_found,
        'Revenue_Records_With_API': matched_records,
        'Well_Match_Rate_Percent': round(match_rate, 2),
        'Record_Match_Rate_Percent': round((matched_records/len(revenue_df)*100), 2),
        'Unmatched_Wells': total_unique_wells - matches_found
    }
    
    # Export results
    print(f"\nExporting results to {output_file}...")
    
    try:
        # Main merged data
        revenue_df.to_csv(output_file, index=False)
        
        # Create additional files for analysis
        base_name = output_file.replace('.csv', '')
        
        # Match details
        if match_details:
            pd.DataFrame(match_details).to_csv(f"{base_name}_match_details.csv", index=False)
        
        # Unmatched wells
        unmatched = revenue_df[revenue_df['matched_api_number'] == ''].drop_duplicates(subset=['Well'])
        if not unmatched.empty:
            unmatched[['Well', 'Operator', 'Well Product', 'Type Desc']].to_csv(f"{base_name}_unmatched.csv", index=False)
        
        # Summary
        pd.DataFrame([summary_stats]).to_csv(f"{base_name}_summary.csv", index=False)
        
        print(f"Success! Results saved to:")
        print(f"- Main file: {output_file}")
        print(f"- Match details: {base_name}_match_details.csv")
        print(f"- Unmatched wells: {base_name}_unmatched.csv")
        print(f"- Summary: {base_name}_summary.csv")
        return True
        
    except Exception as e:
        print(f"Error saving file: {e}")
        return False

def analyze_matching_potential(revenue_file, api_file):
    """
    Analyze the data to understand matching potential before running the full merge
    """
    print("Analyzing matching potential...")
    
    try:
        revenue_df = pd.read_csv(revenue_file)
        api_df = pd.read_csv(api_file)
        
        # Sample well names from both files
        print("\nSample Revenue well names:")
        revenue_samples = revenue_df['Well'].head(10).tolist()
        for i, well in enumerate(revenue_samples, 1):
            print(f"{i:2d}. {well}")
        
        print("\nSample API well names:")
        api_samples = api_df['Well Name'].head(10).tolist()
        for i, well in enumerate(api_samples, 1):
            print(f"{i:2d}. {well}")
        
        # Analyze operators
        print(f"\nRevenue operators ({revenue_df['Operator'].nunique()} unique):")
        rev_operators = revenue_df['Operator'].value_counts().head(5)
        for op, count in rev_operators.items():
            print(f"  {op}: {count} records")
        
        print(f"\nAPI operators ({api_df['Operator'].nunique()} unique):")
        api_operators = api_df['Operator'].value_counts().head(5)
        for op, count in api_operators.items():
            print(f"  {op}: {count} wells")
        
        # Check for common operators
        rev_ops = set(revenue_df['Operator'].str.upper().str.strip())
        api_ops = set(api_df['Operator'].str.upper().str.strip())
        common_ops = rev_ops.intersection(api_ops)
        
        print(f"\nCommon operators: {len(common_ops)}")
        for op in list(common_ops)[:5]:
            print(f"  {op}")
        
    except Exception as e:
        print(f"Error during analysis: {e}")

# Usage
if __name__ == "__main__":
    # File paths
    revenue_file_path = "Revenue Statements for API Pruposes.csv"
    api_file_path = "nm_api_wells.csv"
    output_path = "merged_well_data.csv"
    
    # First, analyze the data
    print("="*60)
    print("STEP 1: ANALYZING DATA")
    print("="*60)
    analyze_matching_potential(revenue_file_path, api_file_path)
    
    # Then run the merge
    print("\n" + "="*60)
    print("STEP 2: RUNNING MERGE")
    print("="*60)
    success = merge_well_data_csv(revenue_file_path, api_file_path, output_path)
    
    if success:
        print(f"\n{'='*60}")
        print("MERGE COMPLETED SUCCESSFULLY!")
        print("="*60)
        print(f"Main results: {output_path}")
        print("\nNext steps:")
        print("1. Review the match_details.csv file to see confidence scores")
        print("2. Check unmatched.csv for wells that need manual review")
        print("3. Consider adjusting matching thresholds if needed")
        print("4. Manually verify high-confidence matches for accuracy")
    else:
        print("Merge failed. Please check the error messages above.")

# Additional utility function to test different thresholds
def test_threshold_impact(revenue_file, api_file, thresholds=[40, 50, 60, 70, 80]):
    """
    Test how different confidence thresholds affect matching results
    """
    print("Testing different confidence thresholds...")
    
    # This would require modifying the main function to accept threshold as parameter
    # For now, it's a placeholder for future enhancement
    for threshold in thresholds:
        print(f"Threshold {threshold}%: (would need to implement)")