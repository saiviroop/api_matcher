import pandas as pd
import numpy as np
from fuzzywuzzy import fuzz, process
import re
from openpyxl import load_workbook

class WellDataMerger:
    def __init__(self, revenue_file_path, api_file_path):
        """
        Initialize the merger with file paths
        """
        self.revenue_file_path = revenue_file_path
        self.api_file_path = api_file_path
        self.revenue_df = None
        self.api_df = None
        self.merged_df = None
        
    def load_files(self):
        """
        Load both Excel files
        """
        print("Loading Excel files...")
        
        # Load Revenue Statements file
        self.revenue_df = pd.read_excel(self.revenue_file_path)
        print(f"Revenue file loaded: {len(self.revenue_df)} records")
        print("Revenue file columns:", list(self.revenue_df.columns))
        
        # Load API wells file  
        self.api_df = pd.read_excel(self.api_file_path)
        print(f"API file loaded: {len(self.api_df)} records")
        print("API file columns:", list(self.api_df.columns))
        
    def clean_well_names(self):
        """
        Clean and standardize well names for better matching
        """
        print("Cleaning well names...")
        
        # For Revenue file - based on the screenshot structure
        # Assuming columns: Well (D), Type (E), Product (F), etc.
        if 'Well' in self.revenue_df.columns and 'Type' in self.revenue_df.columns:
            # Combine Well and Type to create full well identifier
            self.revenue_df['well_base'] = self.revenue_df['Well'].astype(str).str.strip()
            self.revenue_df['operator'] = self.revenue_df['Type'].astype(str).str.strip()
            self.revenue_df['well_full'] = self.revenue_df['well_base'] + ' ' + self.revenue_df['operator']
            
            # Clean the full well name
            self.revenue_df['well_clean'] = self.revenue_df['well_full'].str.upper()
            self.revenue_df['well_clean'] = self.revenue_df['well_clean'].str.replace(r'[^A-Z0-9\s]', '', regex=True)
            self.revenue_df['well_clean'] = self.revenue_df['well_clean'].str.replace(r'\s+', ' ', regex=True).str.strip()
        
        # For API file - based on the screenshot structure  
        # Assuming 'Well' column contains well names like "BELGIAN BLUE 28/"
        if 'Well' in self.api_df.columns:
            self.api_df['well_clean'] = self.api_df['Well'].astype(str).str.upper()
            self.api_df['well_clean'] = self.api_df['well_clean'].str.replace(r'[^A-Z0-9\s]', '', regex=True)
            self.api_df['well_clean'] = self.api_df['well_clean'].str.replace(r'\s+', ' ', regex=True).str.strip()
            
        # Extract API numbers (assuming they're in the first column)
        api_column = self.api_df.columns[0]  # First column should contain API numbers
        self.api_df['api_number'] = self.api_df[api_column].astype(str)
        
    def extract_well_components(self, well_name):
        """
        Extract components from well names for better matching
        """
        well_name = str(well_name).upper().strip()
        
        # Extract well type
        well_type = ''
        if 'GAS' in well_name:
            well_type = 'GAS'
        elif 'OIL' in well_name:
            well_type = 'OIL'
        elif 'CRUDE' in well_name:
            well_type = 'CRUDE'
            
        # Extract operator type
        operators = ['WORKING', 'AD VALOR', 'CONSERVA', 'EMERGENC', 'SEVERANC', 'OVERRIDIN']
        operator = ''
        for op in operators:
            if op in well_name:
                operator = op
                break
                
        # Extract numbers
        numbers = re.findall(r'\d+', well_name)
        
        return {
            'well_type': well_type,
            'operator': operator,
            'numbers': numbers,
            'clean_name': well_name
        }
    
    def fuzzy_match_wells(self, threshold=80):
        """
        Perform fuzzy matching between revenue and API wells
        """
        print(f"Starting fuzzy matching with threshold {threshold}%...")
        
        matches = []
        unmatched_revenue = []
        
        for idx, revenue_row in self.revenue_df.iterrows():
            revenue_well = revenue_row['well_clean']
            revenue_components = self.extract_well_components(revenue_well)
            
            best_match = None
            best_score = 0
            best_api_idx = None
            
            # Try to match with each API well
            for api_idx, api_row in self.api_df.iterrows():
                api_well = api_row['well_clean']
                
                # Calculate different similarity scores
                ratio_score = fuzz.ratio(revenue_well, api_well)
                partial_score = fuzz.partial_ratio(revenue_well, api_well)
                token_sort_score = fuzz.token_sort_ratio(revenue_well, api_well)
                token_set_score = fuzz.token_set_ratio(revenue_well, api_well)
                
                # Use the highest score
                max_score = max(ratio_score, partial_score, token_sort_score, token_set_score)
                
                # Bonus for same well type
                api_components = self.extract_well_components(api_well)
                if revenue_components['well_type'] == api_components['well_type'] and revenue_components['well_type']:
                    max_score += 5
                
                if max_score > best_score:
                    best_score = max_score
                    best_match = api_row
                    best_api_idx = api_idx
            
            if best_score >= threshold:
                match_info = {
                    'revenue_idx': idx,
                    'api_idx': best_api_idx,
                    'revenue_well': revenue_row['well_full'],
                    'revenue_well_clean': revenue_well,
                    'api_well': best_match['Well'],
                    'api_well_clean': best_match['well_clean'],
                    'api_number': best_match['api_number'],
                    'confidence_score': best_score,
                    'revenue_data': revenue_row.to_dict(),
                    'api_data': best_match.to_dict()
                }
                matches.append(match_info)
                print(f"Match found: {revenue_well[:30]}... -> {best_match['Well'][:30]}... (Score: {best_score})")
            else:
                unmatched_revenue.append({
                    'idx': idx,
                    'well_name': revenue_row['well_full'],
                    'best_score': best_score,
                    'best_match': best_match['Well'] if best_match is not None else 'None'
                })
                print(f"No match: {revenue_well[:30]}... (Best score: {best_score})")
        
        self.matches = matches
        self.unmatched_revenue = unmatched_revenue
        
        print(f"\nMatching Results:")
        print(f"Total revenue records: {len(self.revenue_df)}")
        print(f"Total API records: {len(self.api_df)}")
        print(f"Matched records: {len(matches)}")
        print(f"Unmatched revenue records: {len(unmatched_revenue)}")
        
        return matches, unmatched_revenue
    
    def create_merged_dataframe(self):
        """
        Create merged dataframe with API numbers added to revenue data
        """
        print("Creating merged dataframe...")
        
        # Start with the original revenue dataframe
        self.merged_df = self.revenue_df.copy()
        
        # Add API-related columns
        self.merged_df['api_number'] = ''
        self.merged_df['api_well_name'] = ''
        self.merged_df['match_confidence'] = 0
        self.merged_df['match_status'] = 'Unmatched'
        
        # Fill in the matched data
        for match in self.matches:
            idx = match['revenue_idx']
            self.merged_df.loc[idx, 'api_number'] = match['api_number']
            self.merged_df.loc[idx, 'api_well_name'] = match['api_well']
            self.merged_df.loc[idx, 'match_confidence'] = match['confidence_score']
            self.merged_df.loc[idx, 'match_status'] = 'Matched'
        
        return self.merged_df
    
    def export_results(self, output_file='merged_well_data.xlsx'):
        """
        Export results to Excel file with multiple sheets
        """
        print(f"Exporting results to {output_file}...")
        
        with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
            # Main merged data
            self.merged_df.to_excel(writer, sheet_name='Merged_Data', index=False)
            
            # Detailed matches
            if self.matches:
                matches_df = pd.DataFrame([
                    {
                        'Revenue_Well': m['revenue_well'],
                        'API_Number': m['api_number'],
                        'API_Well': m['api_well'],
                        'Confidence_Score': m['confidence_score']
                    }
                    for m in self.matches
                ])
                matches_df.to_excel(writer, sheet_name='Matches_Detail', index=False)
            
            # Unmatched records
            if self.unmatched_revenue:
                unmatched_df = pd.DataFrame(self.unmatched_revenue)
                unmatched_df.to_excel(writer, sheet_name='Unmatched_Revenue', index=False)
            
            # Summary statistics
            summary_df = pd.DataFrame([
                {'Metric': 'Total Revenue Records', 'Count': len(self.revenue_df)},
                {'Metric': 'Total API Records', 'Count': len(self.api_df)},
                {'Metric': 'Matched Records', 'Count': len(self.matches)},
                {'Metric': 'Unmatched Revenue Records', 'Count': len(self.unmatched_revenue)},
                {'Metric': 'Match Rate (%)', 'Count': round(len(self.matches) / len(self.revenue_df) * 100, 2)}
            ])
            summary_df.to_excel(writer, sheet_name='Summary', index=False)
        
        print(f"Results exported to {output_file}")
    
    def run_complete_merge(self, threshold=80, output_file='merged_well_data.xlsx'):
        """
        Run the complete merging process
        """
        try:
            self.load_files()
            self.clean_well_names()
            self.fuzzy_match_wells(threshold)
            self.create_merged_dataframe()
            self.export_results(output_file)
            
            print("\n" + "="*50)
            print("MERGE COMPLETE!")
            print("="*50)
            print(f"Results saved to: {output_file}")
            
            return True
            
        except Exception as e:
            print(f"Error during merge process: {str(e)}")
            return False

# Usage example
if __name__ == "__main__":
    # Initialize the merger
    merger = WellDataMerger(
        revenue_file_path="Revenue Statements for API Purposes.xlsx",
        api_file_path="nm_api_wells.xlsx"
    )
    
    # Run the complete merge process
    success = merger.run_complete_merge(
        threshold=75,  # 75% similarity threshold
        output_file="merged_wells_with_api.xlsx"
    )
    
    if success:
        print("\nTo improve matching, you can:")
        print("1. Adjust the threshold (lower = more matches, higher = more accurate)")
        print("2. Manually review unmatched records")
        print("3. Add custom matching rules for specific well naming patterns")
    
    # Optional: Show detailed match information
    if hasattr(merger, 'matches') and merger.matches:
        print(f"\nTop 5 matches with highest confidence:")
        sorted_matches = sorted(merger.matches, key=lambda x: x['confidence_score'], reverse=True)
        for i, match in enumerate(sorted_matches[:5]):
            print(f"{i+1}. {match['revenue_well']} -> {match['api_well']} ({match['confidence_score']}%)")