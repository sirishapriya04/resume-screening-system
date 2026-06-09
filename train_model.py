"""
train_model.py
--------------
Trains the resume classification model and saves model + vectorizer artifacts.

Usage:
    python train_model.py

If a real Kaggle dataset CSV is placed at dataset/resumes.csv with columns
['Resume', 'Category'], it will be used automatically. Otherwise this script
generates a rich synthetic dataset so the pipeline can run immediately.
"""

import os
import sys
import random
import warnings
import numpy as np
import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings('ignore')

# Add parent dir to path so utils can be imported when run from project root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.preprocess import clean_text

# ---------------------------------------------------------------------------
# Synthetic data templates
# ---------------------------------------------------------------------------

CATEGORIES = {
    "Data Scientist": [
        "machine learning deep learning neural networks python tensorflow keras pytorch sklearn pandas numpy matplotlib seaborn jupyter statistics regression classification clustering nlp natural language processing computer vision data analysis feature engineering model deployment aws sagemaker",
        "data scientist experience python r machine learning predictive modeling statistical analysis big data hadoop spark sql data visualization tableau power bi a/b testing experimental design hypothesis testing time series forecasting",
        "phd statistics machine learning researcher tensorflow pytorch transformers bert gpt nlp sentiment analysis named entity recognition computer vision object detection image classification convolutional neural network recurrent neural network lstm",
        "data analyst python sql tableau business intelligence kpi dashboards reporting data pipeline etl data warehouse snowflake redshift google bigquery looker data studio statistical modeling forecasting",
    ],
    "Software Engineer": [
        "software engineer java spring boot microservices rest api docker kubernetes ci cd jenkins github actions aws azure gcp sql nosql mongodb redis kafka rabbitmq agile scrum solid principles design patterns",
        "backend developer python django flask fastapi postgresql mysql redis celery rabbitmq docker kubernetes terraform aws lambda serverless unit testing pytest code review git",
        "software developer c++ java golang rust systems programming multithreading concurrency distributed systems high performance computing algorithms data structures operating systems linux tcp ip networking",
        "full stack developer react angular vue nodejs express postgresql mongodb aws docker kubernetes typescript javascript html css agile rest graphql",
    ],
    "Web Developer": [
        "web developer html css javascript react vue angular nodejs express mongodb restful apis responsive design bootstrap tailwind css sass webpack babel git agile frontend",
        "frontend developer react typescript redux hooks context api graphql apollo jest cypress styled components material ui figma adobe xd responsive design accessibility seo performance optimization",
        "wordpress developer php mysql html css javascript jquery woocommerce seo digital marketing google analytics page speed optimization elementor divi theme development plugin development",
        "ui ux developer figma sketch adobe xd html css javascript react prototyping wireframing user research usability testing design systems accessibility wcag",
    ],
    "Java Developer": [
        "java developer spring framework spring boot hibernate jpa rest soap web services junit mockito maven gradle jenkins sonarqube microservices docker kubernetes oracle mysql postgresql",
        "senior java engineer java ee jakarta ee weblogic jboss tomcat messaging jms activemq kafka design patterns architecture solid clean code tdd bdd agile scrum",
        "java software engineer android kotlin java mobile development retrofit room database firebase google play store jetpack compose mvvm clean architecture unit testing",
        "java backend spring cloud netflix oss eureka ribbon zuul hystrix config server distributed tracing zipkin sleuth elk stack monitoring prometheus grafana",
    ],
    "Python Developer": [
        "python developer django flask fastapi sqlalchemy celery redis postgresql aws lambda s3 ec2 docker docker compose kubernetes terraform pytest coverage black flake8 mypy",
        "python engineer data pipelines airflow luigi dbt pandas numpy scipy spark pyspark etl data warehouse cloud computing gcp bigquery dataflow pubsub",
        "automation engineer python selenium playwright pytest robot framework api testing postman rest assured performance testing locust jmeter ci cd jenkins github actions",
        "python backend fastapi pydantic async await asyncio aiohttp websockets graphql strawberry jwt authentication oauth2 redis caching postgresql alembic migrations",
    ],
    "DevOps Engineer": [
        "devops engineer aws azure gcp terraform ansible puppet chef kubernetes docker jenkins gitlab ci github actions monitoring prometheus grafana elk stack splunk security iam networking vpc",
        "site reliability engineer sre kubernetes helm service mesh istio envoy distributed systems reliability availability latency performance incident management postmortem",
        "cloud engineer aws certified solutions architect terraform cloudformation ec2 s3 rds lambda ecs eks route53 cloudfront waf iam vpc networking security automation",
        "platform engineer kubernetes operator custom resource definition admission webhooks service mesh argocd flux gitops helm charts observability tracing metrics logging",
    ],
    "HR": [
        "hr manager human resources recruitment talent acquisition onboarding performance management employee relations compensation benefits compliance labor law payroll hris workday successfactors",
        "talent acquisition specialist sourcing linkedin boolean search screening interviewing offer negotiation employer branding campus recruitment diversity inclusion ats greenhouse lever",
        "hr business partner strategic hr organizational development change management workforce planning succession planning learning development training coaching employee engagement",
        "people operations hr generalist employee lifecycle payroll administration benefits administration compliance reporting diversity equity inclusion employee wellness",
    ],
    "Testing": [
        "qa engineer manual testing automated testing selenium java python pytest robot framework postman api testing jira xray agile scrum regression testing performance testing",
        "test automation engineer selenium webdriver appium mobile testing rest assured junit testng cucumber bdd maven jenkins ci cd performance testing jmeter gatling",
        "quality assurance analyst test planning test cases defect management jira confluence exploratory testing usability testing accessibility testing cross browser testing",
        "sdet software development engineer test java python selenium cypress playwright api testing unit testing integration testing tdd bdd code review",
    ],
    "Web Designing": [
        "web designer ui ux figma sketch adobe xd photoshop illustrator html css javascript responsive design typography color theory branding visual identity user research",
        "graphic designer adobe creative suite illustrator photoshop indesign branding logo design print digital typography layout composition color theory",
        "ux researcher user research usability testing interviews surveys persona creation journey mapping affinity mapping prototype testing accessibility inclusive design",
        "motion designer after effects premiere pro animation video editing motion graphics 3d cinema4d blender brand identity advertising social media content",
    ],
    "Blockchain": [
        "blockchain developer solidity ethereum smart contracts web3 js ethers js hardhat truffle metamask defi nft opensea polygon binance smart chain rust solana near",
        "cryptocurrency developer bitcoin ethereum solana polygon defi protocols uniswap aave compound chainlink oracle cross chain bridges layer2 rollups zk proofs",
        "web3 engineer solidity smart contract auditing security vulnerability assessment reentrancy overflow access control formal verification certora slither foundry",
    ],
    "ETL Developer": [
        "etl developer informatica powercenter abinitio datastage talend pentaho sql plsql unix shell scripting data warehouse oracle teradata netezza data migration",
        "data engineer apache spark pyspark hadoop hive hbase kafka airflow nifi flink aws glue redshift s3 databricks delta lake medallion architecture",
        "bi developer ssrs ssis ssas power bi tableau sql server oracle datawarehouse dimensional modeling star schema snowflake schema data marts reports dashboards",
    ],
    "Operations Manager": [
        "operations manager process improvement lean six sigma supply chain logistics inventory management vendor management kpi reporting budget management team leadership",
        "project manager pmp agile scrum kanban stakeholder management risk management budget tracking resource allocation ms project jira confluence cross functional teams",
        "business analyst requirements gathering uml use cases bpmn process mapping gap analysis cost benefit analysis sql reporting stakeholder communication",
    ],
}

RESUME_TEMPLATE = """
{name}
{email} | {phone} | LinkedIn: linkedin.com/in/{handle}

OBJECTIVE
Experienced {role} seeking challenging opportunities to leverage skills in {skills_summary}.

EXPERIENCE
{company1} | {role} | {year1} – Present
- {bullet1}
- {bullet2}
- {bullet3}

{company2} | Junior {role} | {year2} – {year1}
- {bullet4}
- {bullet5}

EDUCATION
{university} | {degree} | {grad_year}

SKILLS
{skills}

CERTIFICATIONS
{cert}
"""

NAMES = ["Alex Johnson", "Priya Sharma", "David Chen", "Sarah Williams", "Mohamed Ali",
         "Emily Davis", "Rahul Gupta", "Jessica Brown", "Carlos Martinez", "Aisha Patel"]
COMPANIES = ["TechCorp", "Innovatech", "DataSystems", "CloudWorks", "NextGen Solutions",
             "Alpha Technologies", "Beta Systems", "Gamma Corp", "Delta Solutions", "Epsilon Inc"]
UNIVERSITIES = ["MIT", "Stanford University", "IIT Bombay", "Carnegie Mellon", "UC Berkeley",
                "University of Michigan", "Georgia Tech", "University of Toronto", "NUS", "TU Berlin"]
DEGREES = ["B.Tech Computer Science", "M.S. Computer Science", "B.E. Information Technology",
           "M.Tech Software Engineering", "B.Sc Computer Science", "MBA Technology Management"]
CERTS = {
    "Data Scientist": "AWS Certified Machine Learning Specialty, Google Professional Data Engineer",
    "Software Engineer": "AWS Solutions Architect Associate, Oracle Java SE Certified",
    "Web Developer": "Google Associate Android Developer, Meta Frontend Developer Certificate",
    "Java Developer": "Oracle Certified Professional Java Developer, Spring Professional",
    "Python Developer": "Python Institute PCEP, AWS Certified Developer",
    "DevOps Engineer": "CKA Kubernetes Administrator, AWS DevOps Engineer Professional",
    "HR": "SHRM-CP, PHR Human Resources Certification",
    "Testing": "ISTQB Foundation Level, Selenium WebDriver Certification",
    "Web Designing": "Google UX Design Certificate, Adobe Certified Expert",
    "Blockchain": "Certified Blockchain Developer, Ethereum Developer Certification",
    "ETL Developer": "Informatica Certified Developer, AWS Data Analytics Specialty",
    "Operations Manager": "PMP Project Management Professional, Lean Six Sigma Green Belt",
}


def generate_resume(category: str, template_text: str) -> str:
    """Generate a realistic-looking resume for a given category."""
    name = random.choice(NAMES)
    handle = name.lower().replace(" ", "")
    company1 = random.choice(COMPANIES)
    company2 = random.choice([c for c in COMPANIES if c != company1])
    year1 = random.randint(2019, 2022)
    year2 = year1 - random.randint(2, 3)
    grad_year = year2 - random.randint(0, 2)

    words = template_text.split()
    random.shuffle(words)
    chunk1 = ' '.join(words[:20])
    chunk2 = ' '.join(words[20:40])
    chunk3 = ' '.join(words[40:60])
    chunk4 = ' '.join(words[10:30])
    chunk5 = ' '.join(words[30:50])

    resume = RESUME_TEMPLATE.format(
        name=name,
        email=f"{handle}@email.com",
        phone=f"+1-{random.randint(200,999)}-{random.randint(100,999)}-{random.randint(1000,9999)}",
        handle=handle,
        role=category,
        skills_summary=' '.join(words[:8]),
        company1=company1,
        year1=year1,
        bullet1=chunk1,
        bullet2=chunk2,
        bullet3=chunk3,
        company2=company2,
        year2=year2,
        bullet4=chunk4,
        bullet5=chunk5,
        university=random.choice(UNIVERSITIES),
        degree=random.choice(DEGREES),
        grad_year=grad_year,
        skills=template_text[:200],
        cert=CERTS.get(category, "Relevant Industry Certification"),
    )
    return resume


def generate_dataset(n_per_class: int = 60) -> pd.DataFrame:
    """Generate synthetic resume dataset."""
    records = []
    for category, templates in CATEGORIES.items():
        for i in range(n_per_class):
            template = templates[i % len(templates)]
            resume_text = generate_resume(category, template)
            records.append({"Resume": resume_text, "Category": category})
    df = pd.DataFrame(records)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Main training pipeline
# ---------------------------------------------------------------------------

def train():
    print("=" * 60)
    print("  RESUME SCREENING SYSTEM — MODEL TRAINING")
    print("=" * 60)

    # 1. Load or generate dataset
    dataset_path = os.path.join(os.path.dirname(__file__), "dataset", "resumes.csv")
    if os.path.exists(dataset_path):
        print(f"\n[INFO] Loading dataset from {dataset_path}")
        df = pd.read_csv(dataset_path)
        # Normalize column names
        df.columns = [c.strip() for c in df.columns]
        if 'Resume_str' in df.columns:
            df.rename(columns={'Resume_str': 'Resume'}, inplace=True)
        if 'Category' not in df.columns or 'Resume' not in df.columns:
            raise ValueError("CSV must have 'Resume' and 'Category' columns.")
        df = df[['Resume', 'Category']].dropna()
    else:
        print("\n[INFO] No dataset found — generating synthetic training data…")
        df = generate_dataset(n_per_class=60)
        os.makedirs(os.path.dirname(dataset_path), exist_ok=True)
        df.to_csv(dataset_path, index=False)
        print(f"[INFO] Saved synthetic dataset → {dataset_path}")

    print(f"\n[INFO] Dataset shape: {df.shape}")
    print(f"[INFO] Categories:\n{df['Category'].value_counts().to_string()}")

    # 2. Preprocess
    print("\n[INFO] Cleaning and preprocessing text…")
    df['clean_resume'] = df['Resume'].apply(clean_text)

    # 3. Encode labels
    le = LabelEncoder()
    y = le.fit_transform(df['Category'])
    print(f"\n[INFO] Label classes: {list(le.classes_)}")

    # 4. Split
    X_train, X_test, y_train, y_test = train_test_split(
        df['clean_resume'], y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n[INFO] Train size: {len(X_train)} | Test size: {len(X_test)}")

    # 5. TF-IDF vectorization
    print("\n[INFO] Fitting TF-IDF vectorizer…")
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        stop_words='english',
        sublinear_tf=True,
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # 6. Train model
    print("\n[INFO] Training Logistic Regression classifier…")
    model = LogisticRegression(
        max_iter=1000,
        C=5.0,
        solver='lbfgs',
        random_state=42,
    )
    model.fit(X_train_tfidf, y_train)

    # 7. Evaluate
    y_pred = model.predict(X_test_tfidf)
    acc = accuracy_score(y_test, y_pred)

    print(f"\n{'='*60}")
    print(f"  ACCURACY: {acc*100:.2f}%")
    print(f"{'='*60}")
    print("\nCLASSIFICATION REPORT:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    print("CONFUSION MATRIX:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)

    if acc < 0.85:
        print("\n[INFO] Trying Random Forest for higher accuracy…")
        rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
        rf.fit(X_train_tfidf, y_train)
        rf_pred = rf.predict(X_test_tfidf)
        rf_acc = accuracy_score(y_test, rf_pred)
        print(f"  Random Forest Accuracy: {rf_acc*100:.2f}%")
        if rf_acc > acc:
            model = rf
            acc = rf_acc
            print("  [INFO] Using Random Forest as final model.")

    # 8. Save artifacts
    models_dir = os.path.join(os.path.dirname(__file__), "models")
    os.makedirs(models_dir, exist_ok=True)

    model_path = os.path.join(os.path.dirname(__file__), "model.pkl")
    vectorizer_path = os.path.join(os.path.dirname(__file__), "vectorizer.pkl")
    encoder_path = os.path.join(os.path.dirname(__file__), "label_encoder.pkl")

    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vectorizer_path)
    joblib.dump(le, encoder_path)

    print(f"\n[INFO] Saved model → {model_path}")
    print(f"[INFO] Saved vectorizer → {vectorizer_path}")
    print(f"[INFO] Saved label encoder → {encoder_path}")
    print(f"\n✅  Training complete! Final accuracy: {acc*100:.2f}%")

    return model, vectorizer, le


if __name__ == "__main__":
    train()
