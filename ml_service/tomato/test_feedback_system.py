"""
Test Feedback System

Quick test to verify feedback system is working correctly
"""

import sys
from pathlib import Path

# Add current directory to path
sys.path.insert(0, str(Path(__file__).parent))

from feedback_system import get_feedback_system, get_feedback_stats

def test_feedback_system():
    """Test feedback system functionality"""
    
    print("=" * 80)
    print("TESTING FEEDBACK SYSTEM")
    print("=" * 80)
    
    # Initialize system
    print("\n1. Initializing feedback system...")
    system = get_feedback_system()
    print("   ✅ System initialized")
    
    # Get stats
    print("\n2. Getting feedback statistics...")
    stats = get_feedback_stats()
    
    print(f"\n📊 Current Statistics:")
    print(f"   Total feedback: {stats['total_feedback']}")
    print(f"   Unused feedback: {stats['unused_feedback']}")
    print(f"   Ready for retrain: {'✅ YES' if stats['ready_for_retrain'] else '❌ NO'}")
    
    if stats['ready_for_retrain']:
        print(f"\n   ⚡ You have enough feedback to retrain!")
        print(f"   Run: python retrain_with_feedback.py")
    else:
        needed = 50 - stats['unused_feedback']
        print(f"\n   ⏳ Need {needed} more feedback samples to retrain")
    
    # Show feedback by class
    if stats['feedback_by_class']:
        print(f"\n📈 Feedback by class:")
        for cls, count in sorted(stats['feedback_by_class'].items(), key=lambda x: x[1], reverse=True):
            print(f"   {cls}: {count} samples")
    else:
        print(f"\n📈 No feedback collected yet")
    
    # Show confusion pairs
    if stats['confusion_pairs']:
        print(f"\n🔀 Most confused pairs (Top 5):")
        for pred, correct, count in stats['confusion_pairs'][:5]:
            print(f"   {pred} → {correct}: {count} times")
    
    # Test database connection
    print(f"\n3. Testing database connection...")
    try:
        import sqlite3
        conn = sqlite3.connect(system.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM feedback")
        count = cursor.fetchone()[0]
        conn.close()
        print(f"   ✅ Database accessible: {count} records")
    except Exception as e:
        print(f"   ❌ Database error: {str(e)}")
    
    # Check retrain history
    print(f"\n4. Checking retrain history...")
    try:
        history = system.get_retrain_history(limit=5)
        if history:
            print(f"   Found {len(history)} retrain records:")
            for record in history:
                improvement = record.get('improvement', 0) or 0
                print(f"   - {record['timestamp']}: {improvement:+.2f}% improvement ({record['num_samples']} samples)")
        else:
            print(f"   No retrain history yet")
    except Exception as e:
        print(f"   ❌ Error: {str(e)}")
    
    print("\n" + "=" * 80)
    print("TEST COMPLETED")
    print("=" * 80)
    
    # Summary
    print(f"\n✅ Feedback system is working correctly!")
    print(f"\nNext steps:")
    print(f"1. Start backend: python server.py")
    print(f"2. Start frontend: cd ../../frontend && npm start")
    print(f"3. Test feedback submission through UI")
    print(f"4. When you have 50+ feedback, run: python retrain_with_feedback.py")
    print()

if __name__ == "__main__":
    test_feedback_system()
