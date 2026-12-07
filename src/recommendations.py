"""Personalized Skill Recommendation & Placement Preparation Advisor.

Note: These educational rules are intentionally decoupled from the Naive Bayes
machine learning classifier. They provide structured preparation guidance and
do not guarantee placement outcomes.
"""

from __future__ import annotations

from typing import Any


def generate_personalized_recommendations(student_input: dict[str, Any]) -> dict[str, Any]:
    """Analyze a student's academic, skill, and experience profile and return prioritized guidance."""
    recommendations: list[dict[str, str]] = []

    cgpa = float(student_input.get("cgpa", 7.0))
    marks = float(student_input.get("academic_marks", 70.0))
    attendance = float(student_input.get("attendance", 80.0))
    backlogs = int(float(student_input.get("active_backlogs", 0)))
    aptitude = float(student_input.get("aptitude_score", 65.0))
    tech = float(student_input.get("technical_skills", 6.0))
    prog = float(student_input.get("programming_skills", 6.0))
    comm = float(student_input.get("communication_skills", 6.0))
    ps = float(student_input.get("problem_solving", 6.0))
    internships = int(float(student_input.get("internships", 0)))
    certs = int(float(student_input.get("certifications", 0)))
    projects = int(float(student_input.get("projects", 1)))

    if backlogs > 0:
        recommendations.append(
            {
                "area": "Clear Active Backlogs",
                "priority": "High",
                "current": f"{backlogs} active backlog(s)",
                "target": "0 active backlogs",
                "action": "Prioritize clearing all uncleared subjects in the upcoming exam cycle, as most campus recruiters enforce a zero-backlog eligibility criterion.",
            }
        )

    if cgpa < 7.0 or marks < 65.0:
        recommendations.append(
            {
                "area": "Academic Performance & Core Revision",
                "priority": "High" if cgpa < 6.5 else "Medium",
                "current": f"CGPA {cgpa:.2f}, Marks {marks:.1f}%",
                "target": "CGPA 7.5+ / 75%+",
                "action": "Focus on core semester subjects, lab assessments, and structured revision of DBMS, OS, CN, and OOP fundamentals.",
            }
        )

    if aptitude < 65.0:
        recommendations.append(
            {
                "area": "Aptitude & Logical Reasoning",
                "priority": "High" if aptitude < 50.0 else "Medium",
                "current": f"{aptitude:.1f} / 100",
                "target": "75+ / 100",
                "action": "Practice timed quantitative aptitude, probability, data interpretation, and logical reasoning mock tests for 45 minutes daily.",
            }
        )

    if prog < 7.0 or ps < 7.0:
        recommendations.append(
            {
                "area": "Programming & Problem Solving",
                "priority": "High" if prog < 5.5 else "Medium",
                "current": f"Programming {prog:g}/10, Problem Solving {ps:g}/10",
                "target": "7.5+ / 10",
                "action": "Solve 2-3 DSA problems daily covering arrays, strings, recursion, trees, graphs, and dynamic programming with clean time/space complexity analysis.",
            }
        )

    if tech < 7.0:
        recommendations.append(
            {
                "area": "Core Technical Subject Depth",
                "priority": "Medium" if tech >= 5.5 else "High",
                "current": f"{tech:g} / 10",
                "target": "7.5+ / 10",
                "action": "Revise core engineering subjects, SQL queries, system basics, and practice explaining technical architectures clearly.",
            }
        )

    if comm < 7.0:
        recommendations.append(
            {
                "area": "Communication & Interview Preparation",
                "priority": "High" if comm < 5.0 else "Medium",
                "current": f"{comm:g} / 10",
                "target": "7.5+ / 10",
                "action": "Conduct weekly mock HR and technical interviews, practice STAR-format behavioral answers, and participate in group discussions.",
            }
        )

    if internships < 1:
        recommendations.append(
            {
                "area": "Internship & Industry Exposure",
                "priority": "Medium",
                "current": f"{internships} internships",
                "target": "1+ internship",
                "action": "Apply for summer/virtual internships, industry training programs, or open-source mentorships to demonstrate practical work experience.",
            }
        )

    if projects < 2:
        recommendations.append(
            {
                "area": "Academic & Personal Projects",
                "priority": "Medium",
                "current": f"{projects} project(s)",
                "target": "2-3 well-documented projects",
                "action": "Build and deploy 2 end-to-end projects on GitHub with clear README documentation, problem statements, and measurable outcomes.",
            }
        )

    if certs < 2:
        recommendations.append(
            {
                "area": "Relevant Certifications & Resume Preparation",
                "priority": "Low",
                "current": f"{certs} certification(s)",
                "target": "2+ domain certifications",
                "action": "Complete recognized certifications aligned with your target role and tailor a concise 1-page ATS-friendly resume highlighting quantified impact.",
            }
        )

    if attendance < 75.0:
        recommendations.append(
            {
                "area": "Attendance Consistency",
                "priority": "Low" if attendance >= 68.0 else "Medium",
                "current": f"{attendance:.1f}%",
                "target": "80%+",
                "action": "Maintain regular class and placement training attendance to remain eligible for campus recruitment drives.",
            }
        )

    # Always include resume/interview readiness polish if profile is already strong
    if not recommendations:
        recommendations.append(
            {
                "area": "Mock Interviews & Resume Polish",
                "priority": "Low",
                "current": "Strong overall profile",
                "target": "Company-specific readiness",
                "action": "Your profile meets key preparation benchmarks. Focus on company-specific coding patterns, system design basics, and mock interviews.",
            }
        )

    priority_order = {"High": 0, "Medium": 1, "Low": 2}
    recommendations.sort(key=lambda r: priority_order.get(r["priority"], 3))

    checklist = [
        "Update a clean 1-page ATS-friendly resume highlighting projects, internships, and technical skills.",
        "Complete at least 5 timed full-length aptitude and coding mock assessments.",
        "Prepare concise 2-minute walkthroughs for each project and internship listed on your resume.",
        "Revise core CS fundamentals (OOP, DBMS/SQL, Operating Systems, Computer Networks).",
        "Practice 3 behavioral STAR-method interview responses and 2 mock technical interviews.",
    ]

    return {
        "recommendations": recommendations,
        "checklist": checklist,
        "disclaimer": (
            "Educational Advisory Notice: These recommendations are rule-based preparation "
            "suggestions separate from the Naive Bayes statistical model. Completing them improves "
            "readiness but does not guarantee job placement."
        ),
    }
